"""Checkpoint export: Safetensors release bundle & pure-Python GGUF v3 binary writer."""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel
from safetensors import safe_open

from mold_core.ir import ArchitectureSpec

# GGUF v3 constants (https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1


class ExportArtifact(BaseModel):
    format: Literal["safetensors", "gguf_f32", "gguf_f16"]
    output_path: str
    size_bytes: int
    sha256: str
    tensor_count: int


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_safetensors_bundle(
    checkpoint_dir: str | Path,
    output_dir: str | Path,
) -> ExportArtifact:
    """Package a self-contained Safetensors + standalone PyTorch + Tokenizer release bundle."""
    src = Path(checkpoint_dir)
    if not (src / "model.safetensors").is_file():
        raise FileNotFoundError(f"Checkpoint weights not found: {src / 'model.safetensors'}")
    dst = Path(output_dir)
    dst.mkdir(parents=True, exist_ok=True)

    for fname in ("model.safetensors", "config.json", "model.py", "tokenizer.json"):
        src_file = src / fname
        if src_file.is_file():
            shutil.copy2(src_file, dst / fname)

    weights_path = dst / "model.safetensors"
    with safe_open(str(weights_path), framework="numpy") as f:
        tensor_count = len(list(f.keys()))

    artifact = ExportArtifact(
        format="safetensors",
        output_path=str(weights_path.resolve()),
        size_bytes=weights_path.stat().st_size,
        sha256=_sha256_file(weights_path),
        tensor_count=tensor_count,
    )
    (dst / "export_manifest.json").write_text(
        artifact.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return artifact


def _pack_gguf_string(text: str) -> bytes:
    encoded = text.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _pack_kv_str(key: str, val: str) -> bytes:
    return _pack_gguf_string(key) + struct.pack("<I", GGUF_TYPE_STRING) + _pack_gguf_string(val)


def _pack_kv_u32(key: str, val: int) -> bytes:
    return _pack_gguf_string(key) + struct.pack("<II", GGUF_TYPE_UINT32, val)


def _pack_kv_f32(key: str, val: float) -> bytes:
    return _pack_gguf_string(key) + struct.pack("<If", GGUF_TYPE_FLOAT32, val)


def _pad_to_alignment(offset: int, alignment: int = GGUF_ALIGNMENT) -> int:
    rem = offset % alignment
    return 0 if rem == 0 else alignment - rem


def export_gguf(
    checkpoint_dir: str | Path,
    output_path: str | Path,
    dtype: Literal["f16", "f32"] = "f16",
) -> ExportArtifact:
    """Write a spec-compliant GGUF v3 binary file directly from a Mold checkpoint."""
    src = Path(checkpoint_dir)
    for required in ("config.json", "model.safetensors"):
        if not (src / required).is_file():
            raise FileNotFoundError(f"Checkpoint is missing required file '{required}': {src}")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    spec = ArchitectureSpec.from_json_file(src / "config.json")
    ggml_type = GGML_TYPE_F16 if dtype == "f16" else GGML_TYPE_F32
    np_target = np.float16 if dtype == "f16" else np.float32

    tensors: list[tuple[str, tuple[int, ...], bytes]] = []
    with safe_open(str(src / "model.safetensors"), framework="numpy") as f:
        for name in sorted(f.keys()):
            arr = f.get_tensor(name)
            # Cast tensors to target GGUF dtype
            casted = arr.astype(np_target, copy=False)
            tensors.append((name, tuple(int(d) for d in casted.shape), casted.tobytes()))

    kv_entries = [
        _pack_kv_str("general.architecture", "mold"),
        _pack_kv_str("general.name", spec.name),
        _pack_kv_u32("mold.vocab_size", spec.vocab_size),
        _pack_kv_u32("mold.context_length", spec.max_seq_len),
        _pack_kv_u32("mold.embedding_length", spec.d_model),
        _pack_kv_u32("mold.block_count", spec.total_layers),
        _pack_kv_str("mold.pos_encoding", spec.pos_encoding.type),
        _pack_kv_f32("mold.rope_theta", float(spec.pos_encoding.rope_theta)),
    ]

    header = bytearray()
    header.extend(GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kv_entries)))
    for kv in kv_entries:
        header.extend(kv)

    # Tensor info table with aligned data offsets
    data_offset = 0
    tensor_blobs: list[bytes] = []
    for name, shape, raw_bytes in tensors:
        header.extend(_pack_gguf_string(name))
        header.extend(struct.pack("<I", len(shape)))
        # GGUF stores dimensions in inner-to-outer order (reversed vs PyTorch row-major)
        for dim in reversed(shape):
            header.extend(struct.pack("<Q", dim))
        header.extend(struct.pack("<IQ", ggml_type, data_offset))
        pad = _pad_to_alignment(len(raw_bytes))
        tensor_blobs.append(raw_bytes + (b"\x00" * pad))
        data_offset += len(raw_bytes) + pad

    header_pad = _pad_to_alignment(len(header))
    header.extend(b"\x00" * header_pad)

    with out.open("wb") as fh:
        fh.write(header)
        for blob in tensor_blobs:
            fh.write(blob)

    return ExportArtifact(
        format="gguf_f16" if dtype == "f16" else "gguf_f32",
        output_path=str(out.resolve()),
        size_bytes=out.stat().st_size,
        sha256=_sha256_file(out),
        tensor_count=len(tensors),
    )


def inspect_gguf_header(path: str | Path) -> dict[str, Any]:
    """Parse and verify a GGUF binary header (magic, version, tensor count, KV metadata)."""
    raw = Path(path).read_bytes()
    if len(raw) < 24:
        raise ValueError(f"Truncated GGUF file ({len(raw)} bytes < 24-byte header)")
    if raw[:4] != GGUF_MAGIC:
        raise ValueError(f"Invalid GGUF magic: {raw[:4]!r}")
    version, tensor_count, kv_count = struct.unpack_from("<IQQ", raw, 4)
    pos = 24
    metadata: dict[str, Any] = {}

    def _read_str() -> str:
        nonlocal pos
        (length,) = struct.unpack_from("<Q", raw, pos)
        pos += 8
        val = raw[pos : pos + length].decode("utf-8")
        pos += length
        return val

    for _ in range(kv_count):
        key = _read_str()
        (vtype,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        if vtype == GGUF_TYPE_STRING:
            metadata[key] = _read_str()
        elif vtype == GGUF_TYPE_UINT32:
            (metadata[key],) = struct.unpack_from("<I", raw, pos)
            pos += 4
        elif vtype == GGUF_TYPE_FLOAT32:
            (metadata[key],) = struct.unpack_from("<f", raw, pos)
            pos += 4
        else:
            raise ValueError(f"Unsupported GGUF metadata type {vtype} for key '{key}'")

    return {
        "version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "metadata": metadata,
        "size_bytes": len(raw),
    }


def list_checkpoints(runs_dir: str | Path) -> list[dict[str, Any]]:
    """Discover trained Mold checkpoints under a runs root directory."""
    root = Path(runs_dir)
    if not root.is_dir():
        return []
    found: list[dict[str, Any]] = []
    state_files = sorted(
        root.rglob("train_state.json"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    for ckpt in state_files:
        ckpt_dir = ckpt.parent
        if not (ckpt_dir / "model.safetensors").is_file():
            continue
        try:
            state = json.loads(ckpt.read_text(encoding="utf-8"))
            if not isinstance(state, dict):
                continue
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            continue
        run_label = (
            ckpt_dir.parent.parent.name
            if ckpt_dir.parent.name == "run"
            else ckpt_dir.parent.name
        )
        found.append(
            {
                "id": f"{run_label}/{ckpt_dir.name}",
                "path": str(ckpt_dir.resolve()),
                "architecture_name": state.get("architecture_name", "unknown"),
                "step": state.get("step", 0),
                "tokens_seen": state.get("tokens_seen", 0),
                "last_loss": state.get("last_loss", 0.0),
            }
        )
    return found
