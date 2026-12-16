"""transformers integration (skipped when transformers is not installed)."""

from __future__ import annotations

import pytest

transformers = pytest.importorskip("transformers")

from indic_shift.hf import IndicShiftTokenizer  # noqa: E402

TEXTS = ["नमस्ते दुनिया", "আমি বাংলায় কথা বলি।", "Hello, world", "سلام", ""]


@pytest.fixture(scope="module")
def hf():
    return IndicShiftTokenizer.from_name("262k")


def test_same_ids(hf, tok262):
    for text in TEXTS:
        assert hf(text)["input_ids"] == tok262.encode(text)
        assert hf.decode(tok262.encode(text)) == text
    batch = hf(TEXTS)
    assert batch["input_ids"] == tok262.encode_batch(TEXTS)
    assert hf.batch_decode(batch["input_ids"]) == TEXTS


def test_vocab(hf, tok262):
    assert hf.vocab_size == tok262.vocab_size
    assert len(hf) == tok262.vocab_size
    assert hf.all_special_ids == []


def test_added_special_tokens_split_runs(tok262):
    hf = IndicShiftTokenizer.from_name("262k")
    hf.add_special_tokens({"additional_special_tokens": ["<|user|>", "<|end|>"]})
    user, end = hf.convert_tokens_to_ids(["<|user|>", "<|end|>"])
    assert user == tok262.vocab_size and end == tok262.vocab_size + 1
    ids = hf("<|user|>নমস্কার<|end|>")["input_ids"]
    assert ids == [user, *tok262.encode("নমস্কার"), end]
    assert hf.decode(ids) == "<|user|>নমস্কার<|end|>"
    assert hf.decode(ids, skip_special_tokens=True) == "নমস্কার"
    assert len(hf) == tok262.vocab_size + 2


def test_save_and_reload(tmp_path, hf):
    hf.save_pretrained(tmp_path)
    again = IndicShiftTokenizer.from_pretrained(tmp_path)
    assert again.indic_shift.name == "indic-shift-262k"
    assert again("নমস্কার")["input_ids"] == hf("নমস্কার")["input_ids"]
    small = IndicShiftTokenizer.from_name("131k")
    small.save_pretrained(tmp_path / "small")
    assert IndicShiftTokenizer.from_pretrained(tmp_path / "small").vocab_size == 131_072


def test_batch_pairs_padding_and_split_special(tok262):
    hf = IndicShiftTokenizer.from_name("262k")
    hf.add_special_tokens({"pad_token": "<|pad|>", "additional_special_tokens": ["<|user|>", "<|end|>"]})
    user, end = hf.convert_tokens_to_ids(["<|user|>", "<|end|>"])

    batch_special = ["<|user|>नमस्ते<|end|>", "<|user|><|end|>", "", "Hello, world"]
    assert hf(batch_special)["input_ids"] == [
        [user, *tok262.encode("नमस्ते"), end],
        [user, end],
        [],
        tok262.encode("Hello, world"),
    ]
    assert hf.encode("<|user|>नमस्ते<|end|>") == [user, *tok262.encode("नमस्ते"), end]
    assert hf("<|user|>नमस्ते", split_special_tokens=True)["input_ids"] == tok262.encode("<|user|>नमस्ते")

    pairs = [("नमस्ते", "दुनिया"), ("আমি", ""), ("", "Hello"), ("", "")]
    by_args = hf([a for a, _ in pairs], [b for _, b in pairs], padding=True, return_length=True)
    by_tuples = hf(pairs, padding=True, return_length=True)
    assert by_args["input_ids"] == by_tuples["input_ids"]
    assert by_args["attention_mask"] == by_tuples["attention_mask"]
    assert by_args["length"] == by_tuples["length"]
    assert hf(["", ""])["input_ids"] == [[], []]
    assert hf("नमस्ते", "दुनिया")["input_ids"] == tok262.encode("नमस्ते") + tok262.encode("दुनिया")
    assert hf("", "Hello")["input_ids"] == tok262.encode("Hello")

    trunc = hf(TEXTS, truncation=True, max_length=2)
    assert all(len(row) <= 2 for row in trunc["input_ids"])


def test_added_token_flags_match_tokenize():
    hf = IndicShiftTokenizer.from_name("262k")
    hf.add_tokens(
        [
            transformers.AddedToken("<|sw|>", single_word=True),
            transformers.AddedToken("<|ls|>", lstrip=True),
            transformers.AddedToken("<|rs|>", rstrip=True),
        ]
    )
    cases = ["hi<|sw|>there", "hi <|sw|> there", "नमस्ते  <|ls|>  दुनिया", "a <|rs|>   b"]
    expected = [hf.convert_tokens_to_ids(hf.tokenize(c)) for c in cases]
    assert [hf(c)["input_ids"] for c in cases] == expected
    assert hf(cases)["input_ids"] == expected
