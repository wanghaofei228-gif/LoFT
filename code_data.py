import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import json
import math
import time
import random
import hashlib
import argparse
import shutil
from pathlib import Path
from datetime import datetime

import torch
from torch.utils.data import DataLoader
from datasets import load_dataset, load_from_disk
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

from loft_optim.optimizer import LoFTAdamW, AdamW
from loft_optim.clipping import clip_grad_norm


# =====================================================
# 1. 固定实验配置
# =====================================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT/"models/Llama-3.1-8B")).expanduser().resolve()
DATA_DIR = Path(os.getenv("CODE_DATA_DIR", ROOT/"data/code")).expanduser().resolve()
DATA_PATH = DATA_DIR / "train.jsonl"
CACHE_DIR = DATA_DIR / "cache"
CACHE_MANIFEST = DATA_DIR / "manifest.json"
SEED = 42
MAX_LENGTH = 2048
PROMPT_VERSION = "Astra-CodeFeedback-Python105K-v1"
DA_REPO = Path(os.getenv("LORA_DA_DIR", ROOT/"third_party/LoRA-DA")).expanduser().resolve()
DA_SAMPLES = 256
ELIGIBILITY_LENGTH = 512
DA_MAX_LENGTH = MAX_LENGTH

# LoRA configuration: 两组完全相同
RANK = 8
ALPHA = 8
DROPOUT = 0.0

TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "up_proj",
    "down_proj",
]

# Optimizer configuration
LR = 2e-5
BETAS = (0.9, 0.999)
EPS = 1e-4
WEIGHT_DECAY = 0.0
MAX_GRAD_NORM = 1.0

# Single GPU adaptation of global batch 128
GLOBAL_BATCH = 128
MICRO_BATCH = 1
GRAD_ACCUM = GLOBAL_BATCH // MICRO_BATCH

EPOCHS = 1
WARMUP_RATIO = 0.03

NUM_PROC = 4


# =====================================================
# 2. Utility
# =====================================================

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def adapter_hash(model):
    h = hashlib.sha256()

    for name, p in sorted(model.named_parameters()):
        if p.requires_grad:
            h.update(name.encode())
            h.update(
                p.detach().cpu().contiguous().numpy().tobytes()
            )

    return h.hexdigest()


def load_local_tokenizer():
    assert MODEL_PATH.exists(), MODEL_PATH

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True,
        use_fast=True,
    )

    tokenizer.padding_side = "right"

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    assert tokenizer.eos_token_id is not None
    assert tokenizer.is_fast, "需要 Fast Tokenizer 进行精确 Label Masking"

    return tokenizer


# =====================================================
def make_collator(pad_id):

    def collate(features):

        max_len = max(
            len(x["input_ids"])
            for x in features
        )

        bs = len(features)

        input_ids = torch.full(
            (bs, max_len),
            pad_id,
            dtype=torch.long,
        )

        attention_mask = torch.zeros(
            (bs, max_len),
            dtype=torch.long,
        )

        labels = torch.full(
            (bs, max_len),
            -100,
            dtype=torch.long,
        )

        for i, item in enumerate(features):

            n = len(item["input_ids"])

            input_ids[i, :n] = torch.tensor(
                item["input_ids"],
                dtype=torch.long,
            )

            attention_mask[i, :n] = input_ids[i, :n].ne(pad_id)

            labels[i, :n] = torch.tensor(
                item["labels"],
                dtype=torch.long,
            )

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    return collate


# =====================================================

def da_verify_cache():
    info=json.loads(CACHE_MANIFEST.read_text())
    assert info['dataset_sha256']==sha256(DATA_PATH)
    assert info['python_only'] and info['samples']>=DA_SAMPLES and info['max_length']<=MAX_LENGTH
    assert info['samples']==100000 and len(info['calibration_indices'])==256
    assert set(info['calibration_indices']).isdisjoint(info['fully_masked'])
    assert {p.name:sha256(p) for p in CACHE_DIR.iterdir() if p.is_file()}==info['cache_sha256']
    return info

def da_inputs():
    # Bind the initialization to actual tensors and tokenized rows, not just paths.
    files = sorted(MODEL_PATH.glob("*.safetensors")) + sorted(CACHE_DIR.glob("*.arrow"))
    return {str(path): sha256(path) for path in files}
