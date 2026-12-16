"""Hugging Face ``transformers`` integration (optional; needs ``pip install 'indic-shift[transformers]'``).

    from indic_shift.hf import IndicShiftTokenizer

    tok = IndicShiftTokenizer.from_name("262k")
    batch = tok(["नमस्ते दुनिया", "Hello"])
    tok.save_pretrained("my-tokenizer")          # reload with IndicShiftTokenizer.from_pretrained

This is a Python ("slow") tokenizer. ``transformers`` splits text at added tokens and tokenizes each
piece separately, and :meth:`IndicShiftTokenizer.decode` decodes each run between added tokens
separately, which is exactly the per-run semantics of Indic Shift. The tokenizer defines no special
tokens and adds none; models add their own with ``add_special_tokens``. Offsets are not supported.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Sequence
from typing import Any

try:
    from transformers import PreTrainedTokenizer
except ImportError as exc:  # pragma: no cover - exercised only without transformers
    raise ImportError("indic_shift.hf needs transformers: pip install 'indic-shift[transformers]'") from exc

from . import __version__
from ._tokenizer import load

__all__ = ["IndicShiftTokenizer"]

VOCAB_FILE = "indic_shift.json"
_HAS_BATCH_ENCODE_PLUS = hasattr(PreTrainedTokenizer, "_batch_encode_plus")


class IndicShiftTokenizer(PreTrainedTokenizer):  # type: ignore[misc]
    """``transformers`` tokenizer backed by the bundled Indic Shift tokenizer."""

    vocab_files_names = {"vocab_file": VOCAB_FILE}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, vocab_file: str | None = None, name: str = "indic-shift-262k", **kwargs: Any) -> None:
        if vocab_file is not None:
            with open(vocab_file, encoding="utf-8") as f:
                name = json.load(f)["name"]
        self._ist = load(name)
        self._vocab: dict[str, int] = self._ist._bpe.get_vocab(with_added_tokens=False)
        self._inv: dict[int, str] = {i: t for t, i in self._vocab.items()}
        self._split_cache: tuple[tuple[str, ...], Callable[[str], list[str]]] | None = None
        kwargs.setdefault("clean_up_tokenization_spaces", False)
        super().__init__(**kwargs)

    @classmethod
    def from_name(cls, name: str = "262k", **kwargs: Any) -> IndicShiftTokenizer:
        """Tokenizer for a bundled name: ``"262k"`` or ``"131k"`` (or the full names)."""
        return cls(name=name, **kwargs)

    @property
    def indic_shift(self):
        """The underlying :class:`indic_shift.Tokenizer`."""
        return self._ist

    @property
    def vocab_size(self) -> int:
        return self._ist.vocab_size

    def __len__(self) -> int:
        return self._ist.vocab_size + sum(1 for i in self.added_tokens_decoder if i >= self._ist.vocab_size)

    def get_vocab(self) -> dict[str, int]:
        vocab = dict(self._vocab)
        vocab.update(self.added_tokens_encoder)
        return vocab

    def _tokenize(self, text: str, **kwargs: Any) -> list[str]:
        inv = self._inv
        return [inv[i] for i in self._ist.encode(text)]

    def _convert_token_to_id(self, token: str) -> int | None:
        return self._vocab.get(token)

    def _convert_id_to_token(self, index: int) -> str | None:
        return self._inv.get(index)

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        return self._ist.decode([self._vocab[t] for t in tokens])

    def _added_splitter(self) -> Callable[[str], list[str]]:
        enc = self.added_tokens_encoder
        key = tuple(enc)
        cached = self._split_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        if len(key) <= 512 and all(key):
            firsts = {t[0] for t in key}
            if all(c not in firsts for t in key for c in t[1:]):
                splitter: Callable[[str], list[str]] = re.compile(
                    "(" + "|".join(re.escape(t) for t in sorted(key, key=len, reverse=True)) + ")"
                ).split
                self._split_cache = (key, splitter)
                return splitter
        return self.tokens_trie.split

    def _encode_texts(self, texts: Sequence[str]) -> list[list[int]] | None:
        """Encode plain strings directly to ids, batching all non-added runs through ``encode_batch``."""
        enc = self.added_tokens_encoder
        if not enc:
            if len(texts) == 1:
                return [self._ist.encode(texts[0])]
            return self._ist.encode_batch(texts)
        if any(t.lstrip or t.rstrip or t.single_word for t in self.added_tokens_decoder.values()) or any(
            t not in enc for t in self.all_special_tokens
        ):
            return None
        split = self._added_splitter()
        parts_per_text: list[list[str]] = []
        runs: list[str] = []
        for text in texts:
            parts = [p for p in split(text) if p]
            parts_per_text.append(parts)
            for p in parts:
                if p not in enc:
                    runs.append(p)
        encoded_runs = iter(self._ist.encode_batch(runs)) if runs else iter(())
        out: list[list[int]] = []
        for parts in parts_per_text:
            ids: list[int] = []
            for p in parts:
                added_id = enc.get(p)
                if added_id is not None:
                    ids.append(added_id)
                else:
                    ids.extend(next(encoded_runs))
            out.append(ids)
        return out

    def _encode_inputs(self, text: Any, text_pair: Any, *, wrap_4x: bool) -> tuple[Any, Any]:
        """Pre-encode plain strings/batches to ids before delegating to transformers."""
        if isinstance(text, str) and (text_pair is None or isinstance(text_pair, str)):
            if not text and text_pair is None:
                return text, None
            encoded = self._encode_texts([text] if text_pair is None else [text, text_pair])
            if encoded is None:
                return text, text_pair
            return (encoded[0] or ""), (None if text_pair is None else (encoded[1] or ""))
        if not isinstance(text, (list, tuple)) or not text or isinstance(text[0], int):
            return text, text_pair
        if text_pair is not None:
            if (
                isinstance(text_pair, (list, tuple))
                and len(text_pair) == len(text)
                and all(isinstance(t, str) for t in text)
                and all(isinstance(t, str) for t in text_pair)
            ):
                encoded = self._encode_texts([*text, *text_pair])
                if encoded is not None:
                    n = len(text)
                    return [x or "" for x in encoded[:n]], [x or "" for x in encoded[n:]]
            return text, text_pair
        if all(isinstance(t, str) for t in text):
            encoded = self._encode_texts(text)
            if encoded is not None:
                return ([(x or "", None) for x in encoded] if wrap_4x else [x or "" for x in encoded]), None
        elif all(
            isinstance(t, (list, tuple)) and len(t) == 2 and isinstance(t[0], str) and isinstance(t[1], str)
            for t in text
        ):
            encoded = self._encode_texts([s for pair in text for s in pair])
            if encoded is not None:
                return [(encoded[i] or "", encoded[i + 1] or "") for i in range(0, len(encoded), 2)], None
        return text, text_pair

    def _encode_plus(self, text: Any, text_pair: Any = None, **kwargs: Any) -> Any:  # type: ignore[override]
        if not (
            kwargs.get("is_split_into_words")
            or kwargs.get("return_offsets_mapping")
            or kwargs.get("sanitize_control_tokens")
            or kwargs.get("split_special_tokens")
            or self.split_special_tokens
        ) and (not _HAS_BATCH_ENCODE_PLUS or isinstance(text, str)):
            text, text_pair = self._encode_inputs(text, text_pair, wrap_4x=False)
        return super()._encode_plus(text=text, text_pair=text_pair, **kwargs)

    def _batch_encode_plus(self, batch_text_or_text_pairs: Any, **kwargs: Any) -> Any:
        if not (
            kwargs.get("is_split_into_words")
            or kwargs.get("return_offsets_mapping")
            or kwargs.get("split_special_tokens")
            or self.split_special_tokens
        ):
            batch_text_or_text_pairs, _ = self._encode_inputs(batch_text_or_text_pairs, None, wrap_4x=True)
        return super()._batch_encode_plus(  # type: ignore[misc]
            batch_text_or_text_pairs=batch_text_or_text_pairs, **kwargs
        )

    def _decode(
        self,
        token_ids: int | list[int],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool | None = None,
        **kwargs: Any,
    ) -> str:
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        added = self.added_tokens_decoder
        if not added:
            text = self._ist.decode(token_ids)
        else:
            special = set(self.all_special_ids) if skip_special_tokens else set()
            out: list[str] = []
            run: list[int] = []
            for i in token_ids:
                i = int(i)
                if i in added:
                    if run:
                        out.append(self._ist.decode(run))
                        run = []
                    if not (skip_special_tokens and i in special):
                        out.append(added[i].content)
                else:
                    run.append(i)
            if run:
                out.append(self._ist.decode(run))
            text = "".join(out)
        if clean_up_tokenization_spaces is None:
            clean_up_tokenization_spaces = bool(self.clean_up_tokenization_spaces)
        return self.clean_up_tokenization(text) if clean_up_tokenization_spaces else text

    def save_vocabulary(self, save_directory: str, filename_prefix: str | None = None) -> tuple[str]:
        path = os.path.join(save_directory, (filename_prefix + "-" if filename_prefix else "") + VOCAB_FILE)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"name": self._ist.name, "indic_shift_version": __version__}, f, indent=1)
            f.write("\n")
        return (path,)
