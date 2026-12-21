"""Tokenized memmap binary sharder and zero-copy dataset for from-scratch pretraining."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel
from tokenizers import Tokenizer
from torch.utils.data import Dataset

from mold_runtime.tokenizer import EOS_TOKEN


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


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_memmap_shards(
    texts: Iterable[str],
    tokenizer: Tokenizer,
    output_dir: str | Path,
    val_ratio: float = 0.1,
) -> ShardManifest:
    """Tokenize documents, pack with `<|eos|>`, and write `train.bin` / `val.bin`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    vocab_size = tokenizer.get_vocab_size()
    dtype_name: Literal["uint16", "uint32"] = "uint16" if vocab_size <= 65535 else "uint32"
    np_dtype = np.uint16 if dtype_name == "uint16" else np.uint32
    eos_id = tokenizer.token_to_id(EOS_TOKEN)

    token_ids: list[int] = []
    num_docs = 0
    for doc in texts:
        enc = tokenizer.encode(doc)
        if not enc.ids:
            continue
        token_ids.extend(enc.ids)
        if eos_id is not None:
            token_ids.append(eos_id)
        num_docs += 1

    if len(token_ids) < 8:
        raise ValueError(
            f"Corpus produced only {len(token_ids)} tokens; need at least 8 tokens to build shards."
        )

    arr = np.asarray(token_ids, dtype=np_dtype)
    val_count = max(2, int(len(arr) * val_ratio))
    train_count = len(arr) - val_count
    if train_count < 2:
        train_count = len(arr) // 2
        val_count = len(arr) - train_count

    train_arr = arr[:train_count]
    val_arr = arr[train_count:]

    train_path = out / "train.bin"
    val_path = out / "val.bin"
    train_bytes = train_arr.tobytes()
    val_bytes = val_arr.tobytes()
    train_path.write_bytes(train_bytes)
    val_path.write_bytes(val_bytes)

    manifest = ShardManifest(
        dtype=dtype_name,
        vocab_size=vocab_size,
        num_documents=num_docs,
        total_tokens=int(len(arr)),
        train_tokens=int(len(train_arr)),
        val_tokens=int(len(val_arr)),
        train_path=str(train_path.resolve()),
        val_path=str(val_path.resolve()),
        train_sha256=_sha256_bytes(train_bytes),
        val_sha256=_sha256_bytes(val_bytes),
    )
    (out / "manifest.json").write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return manifest


def load_shard_manifest(shard_dir: str | Path) -> ShardManifest:
    raw = json.loads((Path(shard_dir) / "manifest.json").read_text(encoding="utf-8"))
    return ShardManifest.model_validate(raw)


class MemmapTokenDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Zero-copy contiguous `(input_ids, targets)` token block sampler over a `.bin` shard."""

    def __init__(self, bin_path: str | Path, dtype: Literal["uint16", "uint32"], seq_len: int):
        self.bin_path = Path(bin_path)
        self.np_dtype = np.uint16 if dtype == "uint16" else np.uint32
        self.seq_len = seq_len
        self.data = np.memmap(self.bin_path, dtype=self.np_dtype, mode="r")
        if len(self.data) <= seq_len:
            raise ValueError(
                f"Shard {self.bin_path} has {len(self.data)} tokens, "
                f"which must exceed seq_len={seq_len}."
            )
        self._num_windows = len(self.data) - seq_len

    def __len__(self) -> int:
        return self._num_windows

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = np.asarray(self.data[idx : idx + self.seq_len + 1], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y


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
