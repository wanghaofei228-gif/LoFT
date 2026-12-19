import sys, os
import json
import random
import hashlib
from pathlib import Path

src = Path(sys.argv[1])
out_dir = Path(os.getenv("LOFT_DATA_DIR", Path(__file__).resolve().parent / "data")).expanduser().resolve()
out_dir.mkdir(exist_ok=True)

out = out_dir / "metamathqa_100k_seed42.jsonl"
idx_file = out_dir / "metamathqa_100k_indices.json"
manifest = out_dir / "metamathqa_100k_manifest.json"

if any(p.exists() for p in (out,idx_file,manifest)):
    raise FileExistsError(out_dir)

SEED = 42
SAMPLE_SIZE = 100_000

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

# 统计有效记录
with open(src, "rb") as f:
    total = sum(1 for line in f if line.strip())

assert total >= SAMPLE_SIZE, f"数据不足：{total}"

# 固定随机种子抽样
indices = sorted(random.Random(SEED).sample(range(total), SAMPLE_SIZE))
selected = set(indices)

# 保留原始数据顺序
record_idx = 0
written = 0

with open(src, "rb") as fin, open(out, "wb") as fout:
    for line in fin:
        if not line.strip():
            continue

        if record_idx in selected:
            json.loads(line)
            fout.write(line if line.endswith(b"\n") else line + b"\n")
            written += 1

        record_idx += 1

# 保存索引
with open(idx_file, "w") as f:
    json.dump(indices, f)

# 保存实验数据指纹
info = {
    "source": str(src),
    "source_count": total,
    "sample_count": written,
    "seed": SEED,
    "sampling": "random.sample without replacement",
    "source_sha256": sha256(src),
    "sample_sha256": sha256(out),
    "indices_sha256": sha256(idx_file),
    "indices_file": str(idx_file),
    "dataset_file": str(out)
}

with open(manifest, "w") as f:
    json.dump(info, f, indent=2)

print(json.dumps(info, indent=2))
print("MetaMathQA 100K sampling completed.")
