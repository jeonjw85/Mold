"""Data Foundry / Curator: Parquet/PDF/JSONL/TXT ingest, quality filtering, PII masking,
and Exact + MinHash LSH near-deduplication.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, Field, model_validator
from pypdf import PdfReader

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:01[016789]|\d{2,3})[-.\s]\d{3,4}[-.\s]\d{4}\b")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_KR_RRN_RE = re.compile(r"\b\d{6}-[1-4]\d{6}\b")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")


class CuratorConfig(BaseModel):
    min_chars: int = Field(default=32, ge=1)
    max_chars: int = Field(default=200_000, ge=10)
    min_alpha_ratio: float = Field(default=0.45, ge=0.0, le=1.0)
    max_dup_line_ratio: float = Field(default=0.45, ge=0.0, le=1.0)
    mask_pii: bool = True
    exact_dedup: bool = True
    near_dedup: bool = True
    minhash_threshold: float = Field(default=0.80, gt=0.0, le=1.0)
    minhash_num_perm: int = Field(default=64, ge=16)
    minhash_bands: int = Field(default=16, ge=2)
    shingle_size: int = Field(default=5, ge=2)
    text_column: str = "text"

    @model_validator(mode="after")
    def _validate_bounds(self) -> CuratorConfig:
        if self.min_chars > self.max_chars:
            raise ValueError(
                f"min_chars ({self.min_chars}) cannot exceed max_chars ({self.max_chars})."
            )
        if self.near_dedup and self.minhash_num_perm % self.minhash_bands != 0:
            raise ValueError(
                f"minhash_num_perm ({self.minhash_num_perm}) must be divisible by "
                f"minhash_bands ({self.minhash_bands})."
            )
        return self


class CuratorReport(BaseModel):
    input_docs: int
    kept_docs: int
    dropped_length: int
    dropped_quality: int
    dropped_exact_dup: int
    dropped_near_dup: int
    pii_redactions: int
    output_path: str | None = None
    output_format: Literal["jsonl", "parquet", "memory"] = "memory"


def ingest_documents(paths: list[Path], text_column: str = "text") -> list[str]:
    """Read raw text documents from `.txt`, `.md`, `.jsonl`, `.parquet`, and `.pdf` files."""
    docs: list[str] = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Input file not found: {path}")
        suffix = path.suffix.lower()
        if suffix == ".parquet":
            try:
                table = pq.read_table(path)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"Failed to read Parquet file '{path.name}': {exc}") from exc
            if not table.column_names:
                continue
            col_name = (
                text_column
                if text_column in table.column_names
                else ("content" if "content" in table.column_names else table.column_names[0])
            )
            for val in table[col_name].to_pylist():
                if val is not None and str(val).strip():
                    docs.append(str(val))
        elif suffix == ".pdf":
            try:
                reader = PdfReader(str(path))
                page_texts = [(page.extract_text() or "").strip() for page in reader.pages]
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"Failed to extract text from PDF '{path.name}': {exc}") from exc
            joined = "\n\n".join(t for t in page_texts if t)
            if joined:
                docs.append(joined)
        elif suffix == ".jsonl":
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    val = obj.get(text_column) or obj.get("content") or ""
                    if val and str(val).strip():
                        docs.append(str(val))
        else:
            raw = path.read_text(encoding="utf-8", errors="replace")
            for chunk in raw.split("\n\n"):
                if chunk.strip():
                    docs.append(chunk.strip())
    return docs


def _normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    lines = [_MULTI_SPACE_RE.sub(" ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _mask_pii(text: str) -> tuple[str, int]:
    count = 0
    for pattern, token in (
        (_KR_RRN_RE, "<RRN>"),
        (_EMAIL_RE, "<EMAIL>"),
        (_PHONE_RE, "<PHONE>"),
        (_IPV4_RE, "<IP>"),
    ):
        text, n = pattern.subn(token, text)
        count += n
    return text, count


def _alpha_ratio(text: str) -> float:
    non_ws = [ch for ch in text if not ch.isspace()]
    if not non_ws:
        return 0.0
    # Count Latin/Unicode letters (including Korean Hangul syllables & Jamo)
    letters = sum(1 for ch in non_ws if ch.isalpha())
    return letters / len(non_ws)


def _dup_line_ratio(text: str) -> float:
    lines = [ln for ln in text.splitlines() if ln]
    if len(lines) <= 1:
        return 0.0
    unique = len(set(lines))
    return 1.0 - (unique / len(lines))


def _shingles(text: str, k: int) -> set[int]:
    lowered = re.sub(r"\s+", " ", text.lower()).strip()
    if len(lowered) < k:
        digest = hashlib.blake2b(lowered.encode("utf-8"), digest_size=8).digest()
        return {int.from_bytes(digest, "little")}
    out: set[int] = set()
    for i in range(len(lowered) - k + 1):
        gram = lowered[i : i + k].encode("utf-8")
        out.add(int.from_bytes(hashlib.blake2b(gram, digest_size=8).digest(), "little"))
    return out


class _MinHashLSH:
    """Deterministic NumPy MinHash LSH with exact Jaccard verification.

    Uses 31-bit Mersenne prime (2^31 - 1) so `x * a + b < 2^62` never overflows uint64.
    """

    _MERSENNE_PRIME = (1 << 31) - 1

    def __init__(self, num_perm: int = 64, bands: int = 16, threshold: float = 0.8) -> None:
        if num_perm % bands != 0:
            raise ValueError(f"num_perm ({num_perm}) must be divisible by bands ({bands}).")
        self.num_perm = num_perm
        self.bands = bands
        self.rows = num_perm // bands
        self.threshold = threshold
        rng = np.random.default_rng(42)
        self._a = rng.integers(1, self._MERSENNE_PRIME, size=num_perm, dtype=np.uint64)
        self._b = rng.integers(0, self._MERSENNE_PRIME, size=num_perm, dtype=np.uint64)
        self._buckets: list[dict[bytes, list[int]]] = [defaultdict(list) for _ in range(bands)]
        self._shingle_store: list[set[int]] = []

    def _signature(self, shingle_hashes: set[int]) -> np.ndarray:
        prime = np.uint64(self._MERSENNE_PRIME)
        arr = np.fromiter(shingle_hashes, dtype=np.uint64, count=len(shingle_hashes)) % prime
        # Overflow-free universal hashing: max(arr * a + b) < 2^62 < 2^64
        hashed = (arr[:, None] * self._a[None, :] + self._b[None, :]) % prime
        return hashed.min(axis=0)

    def check_and_insert(self, shingle_hashes: set[int]) -> bool:
        """Return True if near-duplicate of an existing doc; otherwise insert and return False."""
        sig = self._signature(shingle_hashes)
        candidates: set[int] = set()
        band_keys: list[bytes] = []
        for b in range(self.bands):
            start = b * self.rows
            key = sig[start : start + self.rows].tobytes()
            band_keys.append(key)
            candidates.update(self._buckets[b].get(key, ()))

        for cand_id in candidates:
            other = self._shingle_store[cand_id]
            inter = len(shingle_hashes & other)
            union = len(shingle_hashes | other)
            if union > 0 and (inter / union) >= self.threshold:
                return True

        doc_id = len(self._shingle_store)
        self._shingle_store.append(shingle_hashes)
        for b, key in enumerate(band_keys):
            self._buckets[b][key].append(doc_id)
        return False


def curate_documents(
    docs: Iterable[str],
    config: CuratorConfig | None = None,
    output_path: str | Path | None = None,
) -> tuple[list[str], CuratorReport]:
    """Filter, mask PII, and deduplicate (Exact + MinHash LSH) a document stream."""
    cfg = config or CuratorConfig()

    input_docs = 0
    dropped_length = 0
    dropped_quality = 0
    dropped_exact_dup = 0
    dropped_near_dup = 0
    pii_redactions = 0

    seen_hashes: set[str] = set()
    lsh = (
        _MinHashLSH(
            num_perm=cfg.minhash_num_perm,
            bands=cfg.minhash_bands,
            threshold=cfg.minhash_threshold,
        )
        if cfg.near_dedup
        else None
    )

    kept: list[str] = []
    for raw in docs:
        input_docs += 1
        text = _normalize_text(raw)
        if len(text) < cfg.min_chars or len(text) > cfg.max_chars:
            dropped_length += 1
            continue

        low_alpha = _alpha_ratio(text) < cfg.min_alpha_ratio
        high_dup = _dup_line_ratio(text) > cfg.max_dup_line_ratio
        if low_alpha or high_dup:
            dropped_quality += 1
            continue

        if cfg.mask_pii:
            text, redacted = _mask_pii(text)
            pii_redactions += redacted

        if cfg.exact_dedup:
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if digest in seen_hashes:
                dropped_exact_dup += 1
                continue
            seen_hashes.add(digest)

        if lsh is not None:
            sh = _shingles(text, cfg.shingle_size)
            if lsh.check_and_insert(sh):
                dropped_near_dup += 1
                continue

        kept.append(text)

    out_fmt: Literal["jsonl", "parquet", "memory"] = "memory"
    out_str: str | None = None
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out_str = str(out.resolve())
        if out.suffix.lower() == ".parquet":
            out_fmt = "parquet"
            table = pa.table({cfg.text_column: kept})
            pq.write_table(table, out)
        else:
            out_fmt = "jsonl"
            with out.open("w", encoding="utf-8") as fh:
                for doc in kept:
                    fh.write(json.dumps({cfg.text_column: doc}, ensure_ascii=False) + "\n")

    report = CuratorReport(
        input_docs=input_docs,
        kept_docs=len(kept),
        dropped_length=dropped_length,
        dropped_quality=dropped_quality,
        dropped_exact_dup=dropped_exact_dup,
        dropped_near_dup=dropped_near_dup,
        pii_redactions=pii_redactions,
        output_path=out_str,
        output_format=out_fmt,
    )
    return kept, report
