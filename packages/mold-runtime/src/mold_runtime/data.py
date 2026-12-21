"""Streaming multi-shard tokenized memmap binary builder and zero-copy dataset.

Streams arbitrarily large corpora (millions of docs / tens of billions of tokens) directly to
fixed-size `.bin` shards in constant RAM, and provides O(log S) zero-copy memmap indexing
across single or multi-shard splits for PyTorch and Apple MLX pretraining.
"""

from __future__ import annotations

import bisect
import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import BinaryIO, Literal

import numpy as np
import torch
from pydantic import BaseModel, Field
from tokenizers import Tokenizer
from torch.utils.data import Dataset

from mold_runtime.tokenizer import EOS_TOKEN

DEFAULT_SHARD_SIZE_TOKENS = 100_000_000  # 100M tokens/shard (~200 MB uint16 / ~400 MB uint32)


class ShardManifest(BaseModel):
    dtype: Literal["uint16", "uint32"]
    vocab_size: int
    num_documents: int
    total_tokens: int
    train_tokens: int
    val_tokens: int
    train_path: str
    val_path: str
    train_sha256: str
    val_sha256: str
    train_shards: list[str] = Field(default_factory=list)
    val_shards: list[str] = Field(default_factory=list)
    shard_size_tokens: int | None = None

    def resolved_train_shards(self) -> list[str]:
        return list(self.train_shards) if self.train_shards else [self.train_path]

    def resolved_val_shards(self) -> list[str]:
        return list(self.val_shards) if self.val_shards else [self.val_path]


class _StreamingShardWriter:
    """Constant-RAM writer that streams token arrays across numbered `.bin` shards."""

    def __init__(
        self,
        out_dir: Path,
        prefix: str,
        np_dtype: type[np.uint16] | type[np.uint32],
        shard_size_tokens: int,
    ) -> None:
        self.out_dir = out_dir
        self.prefix = prefix
        self.np_dtype = np_dtype
        self.shard_size_tokens = max(16, int(shard_size_tokens))
        self.paths: list[Path] = []
        self.total_tokens = 0
        self._current_tokens = 0
        self._fh: BinaryIO | None = None
        self._hasher = hashlib.sha256()

    def _open_next(self) -> None:
        if self._fh is not None:
            self._fh.close()
        idx = len(self.paths)
        path = self.out_dir / f"{self.prefix}_{idx:05d}.bin"
        self.paths.append(path)
        self._fh = path.open("wb")
        self._current_tokens = 0

    def write_tokens(self, tokens: np.ndarray) -> None:
        if tokens.size == 0:
            return
        arr = np.ascontiguousarray(tokens, dtype=self.np_dtype)
        offset = 0
        n = int(arr.size)
        while offset < n:
            if self._fh is None or self._current_tokens >= self.shard_size_tokens:
                self._open_next()
            assert self._fh is not None
            room = self.shard_size_tokens - self._current_tokens
            take = min(room, n - offset)
            chunk_bytes = arr[offset : offset + take].tobytes()
            self._fh.write(chunk_bytes)
            self._hasher.update(chunk_bytes)
            self._current_tokens += take
            self.total_tokens += take
            offset += take

    def finalize(self) -> tuple[list[Path], str]:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        if not self.paths:
            empty_path = self.out_dir / f"{self.prefix}.bin"
            empty_path.write_bytes(b"")
            return [empty_path], self._hasher.hexdigest()
        # Preserve classic `train.bin` / `val.bin` naming when everything fits in a single shard
        if len(self.paths) == 1:
            canonical = self.out_dir / f"{self.prefix}.bin"
            if self.paths[0] != canonical:
                self.paths[0].replace(canonical)
                self.paths[0] = canonical
        return self.paths, self._hasher.hexdigest()


def build_memmap_shards(
    texts: Iterable[str],
    tokenizer: Tokenizer,
    output_dir: str | Path,
    val_ratio: float = 0.1,
    shard_size_tokens: int = DEFAULT_SHARD_SIZE_TOKENS,
    encode_batch_size: int = 512,
) -> ShardManifest:
    """Stream-tokenize documents, pack with `<|eos|>`, and write `.bin` shard(s) in constant RAM."""
    if not (0.0 < val_ratio < 0.5):
        raise ValueError(f"val_ratio must be in (0, 0.5), got {val_ratio}.")
    if shard_size_tokens < 16:
        raise ValueError(f"shard_size_tokens must be >= 16, got {shard_size_tokens}.")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Remove stale shard files from any prior run in the same directory
    for stale in list(out.glob("train*.bin")) + list(out.glob("val*.bin")):
        stale.unlink(missing_ok=True)

    vocab_size = tokenizer.get_vocab_size()
    dtype_name: Literal["uint16", "uint32"] = "uint16" if vocab_size <= 65535 else "uint32"
    np_dtype: type[np.uint16] | type[np.uint32] = (
        np.uint16 if dtype_name == "uint16" else np.uint32
    )
    eos_id = tokenizer.token_to_id(EOS_TOKEN)

    train_writer = _StreamingShardWriter(out, "train", np_dtype, shard_size_tokens)
    val_writer = _StreamingShardWriter(out, "val", np_dtype, shard_size_tokens)

    num_docs = 0
    batch: list[str] = []

    def _flush_batch() -> None:
        nonlocal num_docs
        if not batch:
            return
        encodings = tokenizer.encode_batch(batch)
        train_buf: list[int] = []
        val_buf: list[int] = []
        for enc in encodings:
            if not enc.ids:
                continue
            doc_ids = enc.ids + ([eos_id] if eos_id is not None else [])
            num_docs += 1
            cur_train = train_writer.total_tokens + len(train_buf)
            cur_val = val_writer.total_tokens + len(val_buf)
            cur_total = cur_train + cur_val
            # Deterministic constant-RAM streaming split matching target `val_ratio`
            if cur_train > 0 and (cur_val / max(1, cur_total)) < val_ratio:
                val_buf.extend(doc_ids)
            else:
                train_buf.extend(doc_ids)
        if train_buf:
            train_writer.write_tokens(np.asarray(train_buf, dtype=np_dtype))
        if val_buf:
            val_writer.write_tokens(np.asarray(val_buf, dtype=np_dtype))
        batch.clear()

    try:
        for doc in texts:
            if not doc:
                continue
            batch.append(doc)
            if len(batch) >= max(1, encode_batch_size):
                _flush_batch()
        _flush_batch()
    except Exception:
        train_writer.finalize()
        val_writer.finalize()
        raise

    total_tokens = train_writer.total_tokens + val_writer.total_tokens
    if total_tokens < 8:
        train_writer.finalize()
        val_writer.finalize()
        raise ValueError(
            f"Corpus produced only {total_tokens} tokens; need at least 8 tokens to build shards."
        )

    train_paths, train_sha = train_writer.finalize()
    val_paths, val_sha = val_writer.finalize()

    # Edge case: single-document corpus put all tokens into train -> split tail into val
    if val_writer.total_tokens < 2:
        raw_train = np.fromfile(train_paths[0], dtype=np_dtype)
        val_count = max(2, int(len(raw_train) * val_ratio))
        train_count = len(raw_train) - val_count
        if train_count < 2:
            train_count = len(raw_train) // 2
            val_count = len(raw_train) - train_count
        train_slice = np.ascontiguousarray(raw_train[:train_count], dtype=np_dtype)
        val_slice = np.ascontiguousarray(raw_train[train_count:], dtype=np_dtype)
        train_bytes = train_slice.tobytes()
        val_bytes = val_slice.tobytes()
        train_paths[0].write_bytes(train_bytes)
        val_paths[0].write_bytes(val_bytes)
        train_writer.total_tokens = int(len(train_slice))
        val_writer.total_tokens = int(len(val_slice))
        train_sha = hashlib.sha256(train_bytes).hexdigest()
        val_sha = hashlib.sha256(val_bytes).hexdigest()

    resolved_train = [str(p.resolve()) for p in train_paths]
    resolved_val = [str(p.resolve()) for p in val_paths]
    manifest = ShardManifest(
        dtype=dtype_name,
        vocab_size=vocab_size,
        num_documents=num_docs,
        total_tokens=int(train_writer.total_tokens + val_writer.total_tokens),
        train_tokens=int(train_writer.total_tokens),
        val_tokens=int(val_writer.total_tokens),
        train_path=resolved_train[0],
        val_path=resolved_val[0],
        train_sha256=train_sha,
        val_sha256=val_sha,
        train_shards=resolved_train,
        val_shards=resolved_val,
        shard_size_tokens=shard_size_tokens,
    )
    (out / "manifest.json").write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return manifest


def load_shard_manifest(shard_dir: str | Path) -> ShardManifest:
    raw = json.loads((Path(shard_dir) / "manifest.json").read_text(encoding="utf-8"))
    return ShardManifest.model_validate(raw)


class MemmapTokenDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Zero-copy contiguous `(input_ids, targets)` sampler over one or many `.bin` shards."""

    def __init__(
        self,
        bin_path: str | Path | Sequence[str | Path],
        dtype: Literal["uint16", "uint32"],
        seq_len: int,
    ):
        raw_paths = (
            [bin_path] if isinstance(bin_path, (str, Path)) else list(bin_path)
        )
        if not raw_paths:
            raise ValueError("MemmapTokenDataset requires at least one shard path.")
        self.shard_paths = [Path(p) for p in raw_paths]
        self.bin_path = self.shard_paths[0]
        self.np_dtype = np.uint16 if dtype == "uint16" else np.uint32
        self.seq_len = seq_len

        self.shards: list[np.memmap] = []
        self._cum_windows: list[int] = []
        running = 0
        total_tokens = 0
        for sp in self.shard_paths:
            mm = np.memmap(sp, dtype=self.np_dtype, mode="r")
            total_tokens += len(mm)
            # Only include shards large enough to yield at least one `(x, y)` window
            if len(mm) > seq_len:
                self.shards.append(mm)
                running += len(mm) - seq_len
                self._cum_windows.append(running)

        if running <= 0:
            raise ValueError(
                f"Shard(s) have {total_tokens} tokens total, "
                f"none exceeding seq_len={seq_len}."
            )
        self.data = self.shards[0]
        self._num_windows = running

    @classmethod
    def from_manifest(
        cls,
        manifest: ShardManifest,
        split: Literal["train", "val"],
        seq_len: int,
    ) -> MemmapTokenDataset:
        paths = (
            manifest.resolved_train_shards() if split == "train" else manifest.resolved_val_shards()
        )
        return cls(paths, manifest.dtype, seq_len)

    def __len__(self) -> int:
        return self._num_windows

    def _locate(self, idx: int) -> tuple[np.memmap, int]:
        if idx < 0:
            idx += self._num_windows
        if idx < 0 or idx >= self._num_windows:
            raise IndexError(f"Window index {idx} out of range [0, {self._num_windows}).")
        shard_idx = bisect.bisect_right(self._cum_windows, idx)
        prev = self._cum_windows[shard_idx - 1] if shard_idx > 0 else 0
        return self.shards[shard_idx], idx - prev

    def get_numpy_pair(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        mm, local = self._locate(idx)
        chunk = np.asarray(mm[local : local + self.seq_len + 1], dtype=np.int64)
        return chunk[:-1], chunk[1:]

    def sample_numpy_batch(
        self,
        rng: np.random.Generator,
        batch_size: int,
        dtype: type[np.int32] | type[np.int64] = np.int32,
    ) -> tuple[np.ndarray, np.ndarray]:
        indices = rng.integers(0, self._num_windows, size=batch_size)
        xs = np.empty((batch_size, self.seq_len), dtype=dtype)
        ys = np.empty((batch_size, self.seq_len), dtype=dtype)
        for i, idx in enumerate(indices):
            mm, local = self._locate(int(idx))
            chunk = np.asarray(mm[local : local + self.seq_len + 1], dtype=dtype)
            xs[i] = chunk[:-1]
            ys[i] = chunk[1:]
        return xs, ys

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x_np, y_np = self.get_numpy_pair(idx)
        return torch.from_numpy(x_np), torch.from_numpy(y_np)


# Built-in tiny multilingual (EN + KO + Code) starter corpus for zero-friction smoke pretraining
SAMPLE_CORPUS_DOCS: list[str] = [
    (
        "Transformers process token sequences in parallel using causal self-attention. "
        "Each token attends only to prior tokens so prediction remains autoregressive."
    ),
    (
        "Multi-Head Latent Attention compresses keys and values into a low-rank latent vector, "
        "drastically reducing KV cache memory at long context lengths."
    ),
    (
        "생성형 언어 모델은 이전 토큰들의 문맥을 바탕으로 다음 토큰의 확률 분포를 예측한다. "
        "토크나이저의 어휘 크기와 데이터 품질은 학습 효율과 추론 성능에 직접적인 영향을 준다."
    ),
    (
        "사전학습 단계에서는 텍스트를 고정 길이 시퀀스로 패킹하여 Cross-Entropy 손실을 줄인다. "
        "Warmup-Stable-Decay 학습률 스케줄러는 안정적인 수렴과 체크포인트 재활용에 유리하다."
    ),
    (
        "def rms_norm(x, weight, eps=1e-6):\n"
        "    inv = (x.float().pow(2).mean(-1, keepdim=True) + eps).rsqrt()\n"
        "    return (x.float() * inv).to(x.dtype) * weight\n"
    ),
    (
        "Mixture-of-Experts replaces a dense feed-forward layer with multiple specialized experts "
        "and a lightweight router that activates only the top-k experts per token."
    ),
    (
        "State Space Models maintain a fixed-size recurrent hidden state across sequence steps, "
        "yielding constant O(1) memory per layer during autoregressive decoding."
    ),
    (
        "Apple Silicon unified memory enables local prototyping of compact 10M to 300M models "
        "before scaling the exact same ArchitectureSpec to multi-GPU clusters."
    ),
]


def get_sample_corpus(repeat: int = 40) -> list[str]:
    """Return a clean repeatable starter corpus (~60KB+ when repeat=40) for instant local runs."""
    return SAMPLE_CORPUS_DOCS * repeat
