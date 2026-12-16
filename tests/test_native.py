"""Differential acceptance gates for native hot paths, not performance assertions."""

from __future__ import annotations

import copy
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor

import pytest
from _fuzz import texts

import indic_shift
from indic_shift._transform import Transform


@pytest.fixture(scope="module")
def pairs():
    pytest.importorskip("_indic_shift_native")
    pairs = []
    for size in ("131k", "262k"):
        actual = indic_shift.load(size)
        transform = Transform(json.loads(indic_shift.data_path("transform").read_text()))
        transform._native = None
        reference = indic_shift.Tokenizer(
            actual.name, indic_shift.data_path(size).read_text(), transform, actual.vocab_size
        )
        pairs.append((actual, reference))
    return pairs


def test_native_backend_selected(pairs):
    expected = "python" if os.environ.get("INDIC_SHIFT_DISABLE_NATIVE") else "native"
    assert all(a.backend == expected for a, _ in pairs)


def test_all_scalar_values_as_independent_transform_runs(pairs):
    a, b = pairs[0]
    for cp in range(0x110000):
        if 0xD800 <= cp < 0xE000:
            continue
        s = chr(cp)
        assert a.transform.encode(s) == b.transform.encode(s), (hex(cp), repr(s))


def test_seeded_text_id_and_batch_equivalence(pairs):
    corpus = texts(92457, 50000)
    for a, b in pairs:
        for pos in range(0, len(corpus), 128):
            ss = corpus[pos : pos + 128]
            actual = a.encode_batch(ss)
            expected = b.encode_batch(ss)
            assert actual == expected
            assert a.decode_batch(actual) == b.decode_batch(expected) == ss
            assert a.decode_batch(actual, errors="strict") == ss


def outcome(fn, *args, **kwargs):
    try:
        return ("ok", fn(*args, **kwargs))
    except (ValueError, TypeError, UnicodeError) as e:
        return (type(e).__name__, str(e))


def test_arbitrary_ids_errors_and_streaming_match_reference(pairs):
    rng = random.Random(86154)
    for a, b in pairs:
        corpus = [[rng.randrange(a.vocab_size) for _ in range(rng.randrange(0, 35))] for _ in range(12000)]
        corpus += [[-1], [a.vocab_size], [10**100], [True], [False], [1.0], ["x"], [None]]
        for ids in corpus:
            for errors in ("replace", "strict"):
                assert outcome(a.decode, ids, errors=errors) == outcome(b.decode, ids, errors=errors), (
                    ids,
                    errors,
                )
            # Byte-level partials and malformed transform symbols must preserve
            # the reference's replacement and prefix-emission behavior.
            if all(type(i) is int and 0 <= i < a.vocab_size for i in ids):
                da, db = a.stream_decoder(), b.stream_decoder()
                for i in ids:
                    assert da.step(i) == db.step(i), (ids, i)
                assert da.flush() == db.flush()
        valid = [ids for ids in corpus[:1000]]
        assert a.decode_batch(valid) == b.decode_batch(valid)
        assert a.decode(iter(a.encode("বাংলা தமிழ்"))) == b.decode(iter(b.encode("বাংলা தமிழ்")))


def test_shared_tokenizers_across_caller_threads(pairs):
    ss = texts(7182, 2048)
    for a, b in pairs:
        expected = b.encode_batch(ss)
        with ThreadPoolExecutor(max_workers=8) as pool:
            actual = list(pool.map(a.encode, ss))
            decoded = list(pool.map(a.decode, actual))
        assert actual == expected
        assert decoded == ss


def test_parallel_native_batches_preserve_order(pairs, monkeypatch):
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "true")
    monkeypatch.setenv("RAYON_NUM_THREADS", "4")
    ss = [s * 200 for s in texts(651, 128)]
    for a, b in pairs:
        expected = b.encode_batch(ss)
        assert a.encode_batch(ss) == expected
        assert a.decode_batch(expected) == ss


def test_native_rejects_invalid_dense_table_bounds(pairs):
    native = pytest.importorskip("_indic_shift_native")
    tr = copy.copy(pairs[0][0].transform)
    tr._lm_starts = [0]
    tr._lm_ends = [0x110000]
    with pytest.raises(ValueError, match="Unicode range"):
        native.NativeTransform(tr)
    with pytest.raises(ValueError, match="reserved token count"):
        native.NativeByteTable({}, 2, 256, "invalid-test-table")


def test_all_unicode_letter_and_digit_boundary_ids(pairs):
    # This catches regex Unicode-version and lookaround differences that simple
    # isolated-character and round-trip tests cannot detect.
    for a, b in pairs:
        for start in range(0, 0x110000, 2048):
            ss = [
                "a" + chr(cp) + "b 1" + chr(cp) + "23"
                for cp in range(start, min(start + 2048, 0x110000))
                if not 0xD800 <= cp < 0xE000
            ]
            assert a.encode_batch(ss) == b.encode_batch(ss), hex(start)


def test_explicit_bpe_selection_and_unknown_asset_fallback(pairs, monkeypatch):
    from indic_shift._fast_bpe import load_fast_bpe

    assert load_fast_bpe("{}") is None
    monkeypatch.setenv("INDIC_SHIFT_BPE_BACKEND", "tokenizers")
    assert load_fast_bpe(indic_shift.data_path("131k").read_text()) is None
