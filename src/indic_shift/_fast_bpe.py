"""Optional exact-ID tiktoken execution of the two verified 1.0.0 BPE files.

This never substitutes another model's vocabulary or split rule. Unknown files,
untested tiktoken versions, or an explicit tokenizers selection keep the upstream
engine. Control-token-looking text remains ordinary text.
"""

from __future__ import annotations

import hashlib
import json
import os
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from . import _registry


class FastBPE:
    def __init__(self, encoding: Any) -> None:
        self.encoding = encoding

    def encode(self, wire: str) -> list[int]:
        return self.encoding.encode_ordinary(wire)

    def encode_batch(self, wires: list[str]) -> list[list[int]]:
        parallel = os.environ.get("TOKENIZERS_PARALLELISM", "").lower()
        try:
            workers = max(1, min(32, int(os.environ.get("RAYON_NUM_THREADS", "4"))))
        except ValueError:
            workers = 1
        if (
            parallel not in ("false", "0", "off", "no")
            and workers > 1
            and len(wires) >= 8
            and sum(map(len, wires)) >= 65536
        ):
            return self.encoding.encode_ordinary_batch(wires, num_threads=workers)
        # Avoid a new ThreadPoolExecutor for short batches and one-worker calls.
        return [self.encoding.encode_ordinary(wire) for wire in wires]


def load_fast_bpe(tokenizer_json: str) -> FastBPE | None:
    if os.environ.get("INDIC_SHIFT_BPE_BACKEND", "").lower() == "tokenizers":
        return None
    digest = hashlib.sha256(tokenizer_json.encode("utf-8")).hexdigest()
    if digest not in {record[1] for record in _registry.TOKENIZERS.values()}:
        return None
    try:
        if version("tiktoken") != "0.14.0":
            return None
        import tiktoken
    except (ImportError, PackageNotFoundError):
        return None
    data = json.loads(tokenizer_json)
    model = data["model"]
    vocab = model["vocab"]
    # Canonical merge rank must coincide with its stored token ID.
    if not all(vocab[left + right] == 512 + i for i, (left, right) in enumerate(model["merges"])):
        return None
    visible = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    codepoints = list(visible)
    extra = 256
    for byte in range(256):
        if byte not in visible:
            visible.append(byte)
            codepoints.append(extra)
            extra += 1
    translation = dict(zip(codepoints, map(chr, visible)))
    ranks = {
        token.translate(translation).encode("latin-1"): token_id for token, token_id in vocab.items() if token_id >= 256
    }
    pattern = data["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
    encoding = tiktoken.Encoding(
        name=f"indic-shift-{len(vocab)}-exact",
        pat_str=pattern,
        mergeable_ranks=ranks,
        special_tokens={f"<reserved {i:03d}>": i for i in range(256)},
    )
    return FastBPE(encoding)
