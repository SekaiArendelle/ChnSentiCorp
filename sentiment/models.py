"""CPU 上两种表示共享同一个逻辑回归训练和选择过程。"""

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from transformers import BertModel, BertTokenizerFast

from .prepare import DATA

MAX_LENGTH = 192
BATCH_SIZE = 32
C_GRID = (0.01, 0.1, 1.0, 10.0)


def tfidf():
    return TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True)


def pool(hidden, mask):
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * weights).sum(1) / weights.sum(1).clamp_min(1)


class FrozenEncoder:
    def __init__(self):
        folder = DATA / "model"
        self.tokenizer = BertTokenizerFast(vocab_file=str(folder / "vocab.txt"))
        self.model = BertModel.from_pretrained(
            folder, add_pooling_layer=False, local_files_only=True
        )
        self.model.requires_grad_(False).eval()
        self.scaler = StandardScaler()

    @torch.inference_mode()
    def encode(self, texts):
        # 相近长度放在同一批次，减少 padding；写回时恢复原样本顺序。
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        features = np.empty((len(texts), self.model.config.hidden_size), dtype=np.float32)
        for start in range(0, len(order), BATCH_SIZE):
            ids = order[start : start + BATCH_SIZE]
            batch = self.tokenizer(
                [texts[i] for i in ids],
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_special_tokens_mask=True,
                return_tensors="pt",
            )
            mask = batch["attention_mask"] * (1 - batch.pop("special_tokens_mask"))
            hidden = self.model(**batch).last_hidden_state
            features[ids] = pool(hidden, mask).numpy()
        return features

    def fit_transform(self, texts):
        return self.scaler.fit_transform(self.encode(texts))

    def transform(self, texts):
        return self.scaler.transform(self.encode(texts))


def select(train_x, train_y, val_x, val_y):
    scores = {}
    best = None
    for c in C_GRID:
        model = LogisticRegression(C=c, max_iter=1000).fit(train_x, train_y)
        score = f1_score(val_y, model.predict(val_x), average="macro")
        if not scores or score > max(scores.values()):
            best = model
        scores[c] = float(score)
    return best, scores
