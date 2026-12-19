import os
import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DA_DIR = Path(os.getenv("LORA_DA_DIR", ROOT / "third_party/LoRA-DA")).expanduser().resolve()

sys.path.insert(0, str(DA_DIR))

# 直接复用 ICML 2026 LoRA-DA 官方评测函数
from eval_gsm8k import PROMPT, load_gsm8k, extract_answer
from gsm8k_grader import math_equal


STOP = ["Instruction:", "Instruction", "Response:", "Response"]


def request_json(url, payload=None, timeout=600):
    data = None if payload is None else json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )

    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def generate_batch(base_url, model, prompts, max_tokens):
    payload = {
        "model": model,
        "prompt": prompts,
        "temperature": 0,
        "top_p": 1,
        "max_tokens": max_tokens,
        "stop": STOP,
    }

    url = base_url.rstrip("/") + "/completions"

    for attempt in range(3):
        try:
            result = request_json(url, payload)
            choices = sorted(
                result["choices"],
                key=lambda x: x.get("index", 0)
            )

            if len(choices) != len(prompts):
                raise RuntimeError("返回数量与输入数量不一致")

            return choices

        except Exception:
            if attempt == 2:
                raise
            time.sleep(3 * (attempt + 1))


def evaluate(model, prompts, answers, items, args, output_dir):
    print(f"\n===== 开始评测: {model} =====")

    output_file = output_dir / f"{model}_predictions.jsonl"

    rows = []

    with output_file.open("w", encoding="utf-8") as writer:

        for start in range(0, len(prompts), args.batch_size):
            end = min(start + args.batch_size, len(prompts))

            batch_prompts = prompts[start:end]

            choices = generate_batch(
                args.base_url,
                model,
                batch_prompts,
                args.max_tokens,
            )

            for offset, choice in enumerate(choices):
                idx = start + offset

                completion = choice["text"]
                prediction = extract_answer(completion)
                gold = answers[idx]

                correct = (
                    prediction is not None
                    and (
                        float(prediction) == float(gold)
                        or math_equal(prediction, gold)
                    )
                )

                row = {
                    "index": idx,
                    "question": items[idx]["question"],
                    "gold_answer": gold,
                    "prediction": prediction,
                    "correct": bool(correct),
                    "completion": completion,
                    "finish_reason": choice.get("finish_reason"),
                }

                rows.append(row)

                writer.write(
                    json.dumps(row, ensure_ascii=False) + "\n"
                )

            writer.flush()

            print(
                f"{model}: {end}/{len(prompts)} "
                f"Accuracy={sum(x['correct'] for x in rows)/len(rows):.4%}",
                flush=True,
            )

    total = len(rows)
    correct_count = sum(x["correct"] for x in rows)

    summary = {
        "model": model,
        "evaluation_protocol": "LoRA-DA ICML 2026 official GSM8K-CoT",
        "prompt": PROMPT,
        "num_examples": total,
        "num_correct": correct_count,
        "accuracy": correct_count / total,
        "num_invalid_outputs": sum(
            x["prediction"] is None for x in rows
        ),
        "num_truncated": sum(
            x["finish_reason"] == "length" for x in rows
        ),
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "top_p": 1,
    }

    (output_dir / f"{model}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))

    return rows, summary



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--base-url',default='http://127.0.0.1:8001/v1')
    parser.add_argument('--model', default='loft_v4')
    parser.add_argument('--max-tokens',type=int,default=1024)
    parser.add_argument('--batch-size',type=int,default=128)
    args = parser.parse_args()
    if not args.model.replace('-','').replace('_','').isalnum():
        parser.error('Use a simple model alias')
    data_path = DA_DIR / 'data/gsm8k_test.jsonl'
    prompts,answers = load_gsm8k(str(data_path))
    with data_path.open() as stream:
        items = [json.loads(line) for line in stream if line.strip()]
    assert len(prompts)==len(answers)==len(items)==1319
    args.output.mkdir(parents=True)
    evaluate(args.model,prompts,answers,items,args,args.output)
