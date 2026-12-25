"""Zero-dependency pure-Python SentencePiece/BPE decoder reading HuggingFace tokenizer.json."""

from __future__ import annotations

import json
from pathlib import Path


class SimpleTokenizer:
    """Minimal zero-dependency tokenizer for Cohere Transcribe 2.0 (nano & 2.0)."""

    def __init__(self, tokenizer_json: str | Path) -> None:
        data = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
        vocab = data["model"]["vocab"]
        if isinstance(vocab, dict):
            self._tok2id: dict[str, int] = {k: int(v) for k, v in vocab.items()}
        else:
            self._tok2id = {item[0]: idx for idx, item in enumerate(vocab)}

        self._special_ids: set[int] = set()
        for entry in data.get("added_tokens", ()):
            tid = int(entry["id"])
            self._tok2id[entry["content"]] = tid
            if entry.get("special", False):
                self._special_ids.add(tid)

        max_id = max(self._tok2id.values(), default=-1)
        id2tok = [""] * (max_id + 1)
        for tok, tid in self._tok2id.items():
            id2tok[tid] = tok
        self._id2tok: list[str] = id2tok

        # Precompute byte-fallback table (<0x00> .. <0xFF>) and metaspace-replaced pieces
        self._byte_val: list[int] = [-1] * len(id2tok)
        self._piece_str: list[str] = [""] * len(id2tok)
        for tid, tok in enumerate(id2tok):
            if len(tok) == 6 and tok.startswith("<0x") and tok.endswith(">"):
                try:
                    self._byte_val[tid] = int(tok[3:5], 16)
                    continue
                except ValueError:
                    pass
            self._piece_str[tid] = tok.replace("\u2581", " ")

    def token_to_id(self, token: str) -> int | None:
        return self._tok2id.get(token)

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        special = self._special_ids
        byte_val = self._byte_val
        piece_str = self._piece_str
        n_vocab = len(piece_str)

        out_parts: list[str] = []
        pending_bytes = bytearray()

        for tid in token_ids:
            if skip_special_tokens and tid in special:
                continue
            if tid < 0 or tid >= n_vocab:
                continue
            bv = byte_val[tid]
            if bv >= 0:
                pending_bytes.append(bv)
            else:
                if pending_bytes:
                    out_parts.append(pending_bytes.decode("utf-8", errors="replace"))
                    pending_bytes.clear()
                out_parts.append(piece_str[tid])

        if pending_bytes:
            out_parts.append(pending_bytes.decode("utf-8", errors="replace"))

        text = "".join(out_parts)
        if text.startswith(" "):
            text = text[1:]
        return text
