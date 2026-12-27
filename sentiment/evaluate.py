"""在同一批测试样本上记录两种模型的结果和错误交集。"""

import json
import platform
import re
from pathlib import Path
from time import perf_counter

import sklearn
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from threadpoolctl import threadpool_limits

from .models import FrozenEncoder, select, tfidf
from .prepare import DATA, SPLITS

RULES = {
    "否定": (r"不(?!错|过|仅|但|管|论)|没|无(?!论)|未|别再|难以|并非",),
    "转折": (r"但是|但|可是|不过|然而|虽然|却|尽管|反而",),
    "褒贬并存": (
        r"(?<![不没未无])(?<!不是)(?:不错|很好|满意|喜欢|方便|舒服|干净|推荐|便宜|热情|值得|优秀|精彩)",
        r"不好|很差|太差|失望|讨厌|不满|不便|不值|太贵|垃圾|糟糕|脏|吵|缺点|一般",
    ),
}
RESULTS = Path("results")


def tags(text):
    return [name for name, patterns in RULES.items() if all(re.search(p, text) for p in patterns)]


def metrics(y, pred):
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro"),
        "confusion": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def experiment(factory, texts, labels):
    start = perf_counter()
    encoder = factory()
    loaded = perf_counter()
    train = encoder.fit_transform(texts["train"])
    val = encoder.transform(texts["validation"])
    encoded = perf_counter()
    clf, scores = select(train, labels["train"], val, labels["validation"])
    fitted = perf_counter()
    pred = clf.predict(encoder.transform(texts["test"]))
    end = perf_counter()
    return pred.tolist(), {
        "dimensions": train.shape[1],
        "validation_macro_f1": scores,
        "C": clf.C,
        "seconds": {
            "load": loaded - start,
            "train_val_features": encoded - loaded,
            "select": fitted - encoded,
            "test": end - fitted,
            "total": end - start,
        },
        **metrics(labels["test"], pred),
    }


def errors(rows):
    counts = {}
    for name in ["全部", *RULES]:
        subset = [r for r in rows if name == "全部" or name in r["tags"]]
        counts[name] = {
            "n": len(subset),
            **{key: sum(r[key] != r["label"] for r in subset) for key in ("tfidf", "frozen")},
            "both": sum(r["tfidf"] == r["frozen"] != r["label"] for r in subset),
        }
    return counts


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    rows = {
        s: [
            json.loads(line)
            for line in (DATA / f"{s}.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        for s in SPLITS
    }
    texts = {s: [r["text"] for r in rows[s]] for s in SPLITS}
    labels = {s: [r["label"] for r in rows[s]] for s in SPLITS}
    report = {
        "data": json.loads((DATA / "stats.json").read_text(encoding="utf-8")),
        "environment": {
            "cpu": platform.processor(),
            "system": platform.platform(),
            "torch": torch.__version__,
            "sklearn": sklearn.__version__,
        },
    }
    test = rows["test"]
    for row in test:
        row["tags"] = tags(row["text"])
    with threadpool_limits(limits=1, user_api="blas"):
        for name, factory in [("tfidf", tfidf), ("frozen", FrozenEncoder)]:
            pred, report[name] = experiment(factory, texts, labels)
            print(name, report[name], flush=True)
            for row, label in zip(test, pred, strict=True):
                row[name] = label
    report["errors"] = errors(test)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    out = Path("artifacts")
    out.mkdir(exist_ok=True)
    for name, items in [
        ("predictions", test),
        ("errors", [r for r in test if r["tfidf"] != r["label"] or r["frozen"] != r["label"]]),
    ]:
        (out / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
