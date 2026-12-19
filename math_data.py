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

MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models/Llama-3.1-8B")).expanduser().resolve()
DATA_DIR = Path(os.getenv("LOFT_DATA_DIR", ROOT / "data")).expanduser().resolve()

DATA_PATH = DATA_DIR / "metamathqa_100k_seed42.jsonl"

DATA_MANIFEST = DATA_DIR / "metamathqa_100k_manifest.json"

CACHE_DIR = DATA_DIR / "metamathqa_100k_cotbridge_8192"

CACHE_MANIFEST = DATA_DIR / "metamathqa_100k_cotbridge_8192_manifest.json"

SEED = 42

MAX_LENGTH = 8192

SYSTEM_PROMPT = (
    "You are a math problem solver. "
    "You should think step by step."
)

PROMPT_VERSION = "CoT-Bridge-NeurIPS2025-default-v1"

# LoRA configuration: 两组完全相同
RANK = 8
ALPHA = 8
DROPOUT = 0.05

TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "up_proj",
    "down_proj",
]

# Optimizer configuration
LR = 1e-4
BETAS = (0.9, 0.999)
EPS = 1e-4
WEIGHT_DECAY = 0.0
MAX_GRAD_NORM = 1.0

# Single GPU adaptation of global batch 128
GLOBAL_BATCH = 128
MICRO_BATCH = 1
GRAD_ACCUM = GLOBAL_BATCH // MICRO_BATCH

EPOCHS = 2
WARMUP_RATIO = 0.1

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


def make_prompt(query):
    return (
        f"System: {SYSTEM_PROMPT}\n"
        f"Human: {query}\n"
        "Assistant: "
    )


def quantile(values, q):
    values = sorted(values)
    return values[min(int((len(values) - 1) * q), len(values) - 1)]


def print_distribution(name, values):
    print(
        f"{name}: "
        f"P50={quantile(values, 0.50)}, "
        f"P90={quantile(values, 0.90)}, "
        f"P95={quantile(values, 0.95)}, "
        f"P99={quantile(values, 0.99)}, "
        f"MAX={max(values)}"
    )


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
# 3. Prepare and audit the SAME dataset
# =====================================================

def prepare_data(tokenizer):

    assert DATA_PATH.exists()
    assert DATA_MANIFEST.exists()

    source_manifest = json.loads(
        DATA_MANIFEST.read_text(encoding="utf-8")
    )

    assert source_manifest["sample_count"] == 100000

    data_hash = sha256(DATA_PATH)

    assert data_hash == source_manifest["sample_sha256"]

    prompt_hash = hashlib.sha256(
        (PROMPT_VERSION + SYSTEM_PROMPT).encode()
    ).hexdigest()

    print("===== Dataset source verified =====")
    print("Samples:", source_manifest["sample_count"])
    print("SHA256:", data_hash)

    if CACHE_DIR.exists():

        assert CACHE_MANIFEST.exists(), (
            "发现未完成的预处理缓存，请检查后再处理"
        )

        old = json.loads(
            CACHE_MANIFEST.read_text(encoding="utf-8")
        )

        assert old["dataset_sha256"] == data_hash
        assert old["prompt_sha256"] == prompt_hash
        assert old["max_length"] == MAX_LENGTH
        assert old["eos_token_id"] == tokenizer.eos_token_id

        print("复用已验证的 Tokenized Dataset:", CACHE_DIR)
        return

    print("\n===== Loading local JSONL =====")

    raw = load_dataset(
        "json",
        data_files={"train": str(DATA_PATH)},
        split="train",
    )

    assert len(raw) == 100000

    def tokenize_batch(examples):

        prompts = [
            make_prompt(str(q))
            for q in examples["query"]
        ]

        full_texts = [
            p + str(r)
            for p, r in zip(prompts, examples["response"])
        ]

        encoded = tokenizer(
            full_texts,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_offsets_mapping=True,
        )

        output = {
            "input_ids": [],
            "attention_mask": [],
            "labels": [],
            "prompt_length": [],
            "full_length": [],
            "answer_tokens_full": [],
            "answer_tokens_kept": [],
            "truncated": [],
        }

        eos_id = tokenizer.eos_token_id

        for i, (prompt, full_text) in enumerate(
            zip(prompts, full_texts)
        ):

            ids = list(encoded["input_ids"][i])
            offsets = list(encoded["offset_mapping"][i])

            # Explicitly append exactly one EOS
            if not ids or ids[-1] != eos_id:
                ids.append(eos_id)
                offsets.append(
                    (len(full_text), len(full_text))
                )

            prompt_end = len(prompt)

            # Tokens crossing the prompt/answer boundary
            # are assigned to the answer.
            labels = []

            for j, (token_id, (start, end)) in enumerate(
                zip(ids, offsets)
            ):

                is_eos = (
                    j == len(ids) - 1
                    and token_id == eos_id
                )

                if end > prompt_end or is_eos:
                    labels.append(token_id)
                else:
                    labels.append(-100)

            prompt_tokens = sum(
                1 for start, end in offsets
                if end <= prompt_end
            )

            full_length = len(ids)

            answer_full = sum(
                x != -100 for x in labels
            )

            was_truncated = full_length > MAX_LENGTH

            # Right truncation, recorded explicitly
            ids = ids[:MAX_LENGTH]
            labels = labels[:MAX_LENGTH]

            answer_kept = sum(
                x != -100 for x in labels
            )

            if answer_kept == 0:
                raise RuntimeError(
                    "Sample contains no supervised answer tokens"
                )

            output["input_ids"].append(ids)
            output["attention_mask"].append(
                [1] * len(ids)
            )
            output["labels"].append(labels)

            output["prompt_length"].append(prompt_tokens)
            output["full_length"].append(full_length)

            output["answer_tokens_full"].append(answer_full)
            output["answer_tokens_kept"].append(answer_kept)

            output["truncated"].append(
                int(was_truncated)
            )

        return output

    print("\n===== Tokenizing FULL 100K =====")

    tokenized = raw.map(
        tokenize_batch,
        batched=True,
        batch_size=128,
        num_proc=NUM_PROC,
        remove_columns=raw.column_names,
        desc="CoT-Bridge Prompt Tokenization",
    )

    prompt_lengths = tokenized["prompt_length"]
    full_lengths = tokenized["full_length"]

    truncated_count = sum(tokenized["truncated"])

    lost_answer_tokens = sum(
        a - b
        for a, b in zip(
            tokenized["answer_tokens_full"],
            tokenized["answer_tokens_kept"],
        )
    )

    print("\n===== NEW PROMPT LENGTH AUDIT =====")

    print_distribution(
        "Prompt tokens",
        prompt_lengths,
    )

    print_distribution(
        "Full tokens including EOS",
        full_lengths,
    )

    for limit in [512, 1024, 2048, 4096, 8192]:

        count = sum(
            x > limit for x in full_lengths
        )

        print(
            f"Exceed {limit}: "
            f"{count} ({100 * count / len(full_lengths):.4f}%)"
        )

    print("Truncated samples:", truncated_count)
    print("Lost answer tokens:", lost_answer_tokens)

    audit = {
        "samples": len(tokenized),
        "dataset_sha256": data_hash,
        "prompt_sha256": prompt_hash,
        "max_length": MAX_LENGTH,
        "prompt_p50": quantile(prompt_lengths, 0.50),
        "prompt_p90": quantile(prompt_lengths, 0.90),
        "prompt_p95": quantile(prompt_lengths, 0.95),
        "prompt_p99": quantile(prompt_lengths, 0.99),
        "prompt_max": max(prompt_lengths),
        "full_p50": quantile(full_lengths, 0.50),
        "full_p90": quantile(full_lengths, 0.90),
        "full_p95": quantile(full_lengths, 0.95),
        "full_p99": quantile(full_lengths, 0.99),
        "full_max": max(full_lengths),
        "truncated_samples": truncated_count,
        "lost_answer_tokens": lost_answer_tokens,
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
    }

    audit_path = DATA_DIR / "new_prompt_length_audit.json"

    audit_path.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if truncated_count > 0:

        raise RuntimeError(
            "发现超过8192的样本。"
            "请先检查 new_prompt_length_audit.json，"
            "不要直接开始正式训练。"
        )

    print("\n===== Saving identical tokenized dataset =====")

    tokenized.save_to_disk(str(CACHE_DIR))

    CACHE_MANIFEST.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Saved:", CACHE_DIR)
    print("Dataset preparation completed.")


# =====================================================
# 4. Dynamic padding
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

            attention_mask[i, :n] = 1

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
# 5. Training
# =====================================================

DA_REPO = Path(os.getenv("LORA_DA_DIR", ROOT / "third_party/LoRA-DA")).expanduser().resolve()
DA_COMMIT = "928f484221395b657414b943d425402dc95505e8"
DA_SAMPLES = 256
DA_MAX_LENGTH = 1024
DA_BASELINE_HASH = "ad62ad3a9644fb36150fc2cd48d36680606f6c8d6ba7406973eb343afc4868de"


def da_verify_cache():
    info = json.loads(CACHE_MANIFEST.read_text(encoding="utf-8"))
    assert info["samples"] == 100000
    assert info["dataset_sha256"] == sha256(DATA_PATH) == DA_BASELINE_HASH
    assert info["max_length"] == MAX_LENGTH
    assert info["truncated_samples"] == 0
    assert info["prompt_sha256"] == hashlib.sha256(
        (PROMPT_VERSION + SYSTEM_PROMPT).encode()
    ).hexdigest()
    return info


def da_inputs():
    # Bind the initialization to actual tensors and tokenized rows, not just paths.
    files = sorted(MODEL_PATH.glob("*.safetensors")) + sorted(CACHE_DIR.glob("*.arrow"))
    return {str(path): sha256(path) for path in files}



if __name__ == "__main__":
    prepare_data(load_local_tokenizer())
    da_verify_cache()
