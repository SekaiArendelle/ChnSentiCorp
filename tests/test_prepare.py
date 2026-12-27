from sentiment.prepare import clean, prepare


def test_clean():
    assert clean(" Ａ&amp;Ｂ<br />不\n 好！\u200b") == "A&B 不 好!"


def test_global_dedup():
    def row(text, label=1):
        return {"text": text, "label": label}

    data, stats = prepare(
        {
            "train": [row(" 好 A "), row("差", 0), row(" ")],
            "validation": [row("差")],
            "test": [row("好a"), row("好a")],
        }
    )
    assert not data["train"] and not data["validation"]
    assert len(data["test"]) == 1
    assert stats["train"] == {
        "raw": 3,
        "empty": 1,
        "conflict": 1,
        "duplicate": 1,
        "kept": 0,
        "positive": 0,
    }
