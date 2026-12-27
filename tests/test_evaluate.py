import pytest
import torch

from sentiment.evaluate import errors, metrics, tags
from sentiment.models import pool, select, tfidf


def test_mean_pool_ignores_special_tokens_and_padding():
    hidden = torch.tensor([[[100.0], [2.0], [6.0], [100.0], [9.0]]])
    assert pool(hidden, torch.tensor([[0, 1, 1, 0, 0]])).item() == 4
    assert pool(hidden, torch.zeros(1, 5)).item() == 0


def test_validation_only_transforms():
    encoder = tfidf()
    train = encoder.fit_transform(["满意", "满意", "差劲", "差劲"])
    val = encoder.transform(["满意呀", "差劲呀"])
    clf, scores = select(train, [1, 1, 0, 0], val, [1, 0])
    assert "呀" not in encoder.vocabulary_
    assert scores[clf.C] == 1


def test_metric_conventions():
    result = metrics([0, 0, 1, 1, 1], [0, 1, 0, 0, 1])
    assert result["precision"] == 0.5
    assert result["recall"] == pytest.approx(1 / 3)
    assert result["macro_f1"] == pytest.approx(0.4)
    assert result["confusion"] == [[1, 1], [2, 1]]


def test_overlapping_tags_and_shared_errors():
    assert tags("位置不错") == []
    assert tags("不满意") == ["否定"]
    labels = tags("位置不错但是房间不干净,很差")
    assert set(labels) == {"否定", "转折", "褒贬并存"}
    rows = [{"tags": labels, "tfidf": 1, "frozen": 1, "label": 0}]
    assert errors(rows)["转折"]["both"] == 1
    assert errors(rows)["全部"]["n"] == 1
