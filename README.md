# LoFT V4

Fisher-guided bilateral rank allocation for LoFT on Llama-3.1-8B Base.
The math and Python experiments use the same optimizer and rank policy.
Each run allocates exactly **14,155,776 trainable parameters** across 160
projections, matching uniform rank 8. The target modules are Q, K, V, up and
down in each of 32 layers. The rank range is 1–16. Alpha equals the local
rank, so the adapter scale is 1.

## Method

1. `fisher_cross_rank.py` splits 256 training samples into two folds and
   estimates a shared Fisher metric. It records whitened singular values and
   the opposite fold's projections. Its intermediate rank plan is diagnostic.
2. `score.py` collects token-weighted gradients on those folds. For each
   candidate rank it estimates B-side capture with a nested random A, then
   A-side capture with B from a simulated first Adam update. The estimate
   uses the peak learning rate and the rank-8 clipping reference. It holds
   gradients fixed during that update and does not model later momentum.
3. `policy.py` measures how much spectral energy the other fold supports,
   clipping each projection to the interval from zero to the source singular
   value. It computes each module's change from rank 8 relative to the
   corresponding whole-model total, then takes its minimum over both folds,
   both phases and weighted/unweighted capture. The exact-budget dynamic
   program maximizes the sum of those lower bounds. A nonpositive best bound
   falls back to rank 8. The bound concerns calibration scores only.
4. `train_fisher_rank.py` verifies and uses the final **policy.json**. PEFT
   initializes A randomly and B at zero. No calibration weights are injected.
   The trainer smoke-tests both alternating updates and restores initialization
   and RNG before training.

## Setup

Use Python 3.10 with the packages in requirements.txt and a CUDA BF16 GPU.
Keep assertions enabled. Supply models and data locally. Run from this
repository root. Use separate environments for training, vLLM serving and
sandboxed code evaluation as needed.

```bash
git submodule update --init
export MODEL_PATH=/path/to/Llama-3.1-8B
python test_policy.py
python test_fisher_rank.py
python test_fisher_cross_rank.py
python test_precision.py
```

The optimizer files come from [LoFT](https://github.com/tnurbek/loft/tree/148998d)
under the included MIT license. The [LoRA-DA](https://github.com/zqy0126/LoRA-DA)
submodule supplies Fisher utilities and the GSM8K protocol under its own
terms. Alternatively set LORA_DA_DIR to a local checkout at
`928f484221395b657414b943d425402dc95505e8`.

## Prepare one task

| LOFT_TASK | Source | Train length | Calibration length | Peak LR | Warmup | Dropout |
|---|---|---:|---:|---:|---:|---:|
| math | MetaMathQA, seeded 100K | 8192 | 1024 | 1e-4 | 79 | 0.05 |
| code | CodeFeedback-Python105K, first 100K | 2048 | 2048 | 2e-5 | 24 | 0 |

For math use the original MetaMathQA-395K JSONL. The sampled file is
checked against the original experiment hash. LOFT_DATA_DIR defaults to data.

```bash
export LOFT_TASK=math
python sample_metamathqa.py /path/to/MetaMathQA-395K.jsonl
python math_data.py
```

For code use the [pinned CodeFeedback parquet](https://huggingface.co/datasets/fxmeng/CodeFeedback-Python105K/tree/0f1166c4a469ef03f0899e99a67e025c4ebff1ed).
CODE_DATA_DIR defaults to data/code. The Astra template and first-100K split
are preserved. The first 256 examples with an answer token inside the first
512 tokens determine eligibility. Calibration then uses up to 2048 tokens
for those same indices. The training set was not deduplicated against
HumanEval or MBPP, so potential overlap limits interpretation.

```bash
export LOFT_TASK=code
python prepare_code.py /path/to/train-00000-of-00001.parquet
```

## Run one epoch

Keep LOFT_TASK set for every command. Use fresh directories. Both methods
use seed 42, a global batch of 128, 782 updates, cosine scheduling and length
grouping within updates. The Fisher and bilateral passes run separately.
The second pass holds both folds' gradients in host RAM.

```bash
python test_fisher_cross_rank.py --data
run="runs/$LOFT_TASK-v4"
mkdir -p "$run"
python fisher_cross_rank.py "$run"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python score.py "$run"
python train_fisher_rank.py "$run"
python train_fisher_rank.py "runs/$LOFT_TASK-loft" --baseline
```

For a short run add `--stop-at-warmup` to the training command. Resume with
the same task, paths and method, for example
`python train_fisher_rank.py runs/code-v4 --resume runs/code-v4/checkpoints/step_24/state.pt`.
The native adapter is saved in adapter_final. The inference export pads
both factors with zeros to rank 16, preserving their product.

## GSM8K evaluation

Serve the final adapter using vLLM (experiment version 0.6.6). In the
client environment run `python evaluate.py runs/math-v4/gsm8k`. Repeat with
the baseline adapter and a fresh output directory. Greedy decoding uses
the LoRA-DA prompt and grader on 1,319 questions with a 1,024-token limit.

```bash
python -m vllm.entrypoints.openai.api_server --host 127.0.0.1 --port 8001 \
  --model "$MODEL_PATH" --served-model-name llama31-base --enable-lora \
  --lora-modules loft_v4="$PWD/runs/math-v4/vllm_adapter" --max-lora-rank 16 \
  --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.85 --max-num-seqs 8
```

## Code evaluation

Use a local LiveCodeBench checkout at `28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24`,
all six release_v6 JSONL shards, and the HumanEvalPlus-v0.1.10 and
MbppPlus-v0.2.0 JSONL files in ~/.cache/evalplus. Set EVAL_ENV to an
absolute, self-contained environment with EvalPlus 0.3.1 and LiveCodeBench
dependencies. Use Linux with Bubblewrap and user namespaces. Treat generated
programs as untrusted and run scoring only in isolation. The scripts grade
one greedy response per task. Generation uses the project-specific Astra
wrapper, with limits of 1,024 tokens for EvalPlus and 2,000 for LiveCodeBench.

```bash
export LCB_REPO=/path/to/LiveCodeBench LCB_DATA=/path/to/release_v6
export EVAL_ENV=/path/to/eval-env
python code_eval/tasks.py code_eval/prompts
# Use the vLLM environment for generation.
python code_eval/generate.py runs/code-eval
for method in loft v4; do
  bash code_eval/score_sandbox.sh "runs/code-eval/$method"
  bash code_eval/lcb_sandbox.sh "runs/code-eval/$method"
done
python code_eval/compare.py runs/code-eval
```

Set LOFT_RUN and V4_RUN if using alternate run paths. The comparison reports
paired pass@1, exact McNemar tests, truncation and runner errors. Model
weights, datasets, predictions, checkpoints and local queue services are
excluded from this source release.
