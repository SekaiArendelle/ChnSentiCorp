"""下载固定版本的语料与模型，并按原始划分全局去重。"""

import hashlib
import html
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import requests

DATA = Path("data")
SPLITS = ("test", "validation", "train")  # 同标签重复优先保留评估集


def fetch():
    for name, source in json.loads(Path("sources.json").read_text(encoding="utf-8")).items():
        path = DATA / name
        path.parent.mkdir(parents=True, exist_ok=True)
        expected = source["sha256"]
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            continue
        print("Downloading", name)
        response = requests.get(source["url"], timeout=(15, 120))
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
        path.write_bytes(response.content)


def clean(text):
    text = unicodedata.normalize("NFKC", html.unescape(text or ""))
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"[\u200b\ufeff]", "", text)
    return " ".join(text.split())


def prepare(raw):
    groups = defaultdict(list)
    result = {split: [] for split in SPLITS}
    stats = {}
    for split in SPLITS:
        rows = raw[split]
        stats[split] = {"raw": len(rows), "empty": 0, "conflict": 0, "duplicate": 0}
        for index, row in enumerate(rows):
            text = clean(row["text"])
            label = row["label"]
            if label not in (0, 1):
                raise ValueError(f"Invalid label: {label}")
            if not text:
                stats[split]["empty"] += 1
                continue
            key = text.replace(" ", "").casefold()
            groups[key].append((split, {"id": f"{split}:{index}", "text": text, "label": label}))

    for group in groups.values():
        conflict = len({row["label"] for _, row in group}) > 1
        for i, (split, row) in enumerate(group):
            if conflict or i:
                stats[split]["conflict" if conflict else "duplicate"] += 1
            else:
                result[split].append(row)
    for split, rows in result.items():
        stats[split].update(kept=len(rows), positive=sum(r["label"] for r in rows))
    return result, stats


def main():
    fetch()
    raw = {s: pq.read_table(DATA / "raw" / f"{s}.parquet").to_pylist() for s in SPLITS}
    rows, stats = prepare(raw)
    for split, items in rows.items():
        (DATA / f"{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in items), encoding="utf-8"
        )
    print(json.dumps(stats, indent=2))
    (DATA / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
