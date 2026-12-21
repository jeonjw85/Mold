"""Checkpoint export: Safetensors release bundle & pure-Python GGUF v3 binary writer.

Writes standard llama.cpp-compatible GGUF v3 metadata & tensor layouts for Llama-family
architectures (including `f32`, `f16`, and block-quantized `q8_0`), and falls back cleanly
to `general.architecture = "mold"` for custom hybrid/MLA/MoE/SSM architectures.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import struct
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel
from safetensors import safe_open

from mold_core.ir import ArchitectureSpec, AttentionMixer, DenseFfn

# GGUF v3 constants (https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

DEFAULT_MOLD_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}System: {{ message['content'] }}\n"
    "{% elif message['role'] == 'user' %}User: {{ message['content'] }}\n"
    "{% elif message['role'] == 'assistant' %}Assistant: {{ message['content'] }}<|eos|>\n"
    "{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}Assistant:{% endif %}"
)

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
Q8_0_BLOCK_SIZE = 32

_MOLD_BLOCK_RE = re.compile(r"^blocks\.(\d+)\.(.+)$")


class ExportArtifact(BaseModel):
    format: Literal["safetensors", "gguf_f32", "gguf_f16", "gguf_q8_0"]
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

    for fname in (
        "model.safetensors",
        "config.json",
        "model.py",
        "tokenizer.json",
        "chat_template.jinja",
    ):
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


def _pack_kv_bool(key: str, val: bool) -> bytes:
    return _pack_gguf_string(key) + struct.pack("<IB", GGUF_TYPE_BOOL, 1 if val else 0)


def _pack_kv_str_array(key: str, items: list[str]) -> bytes:
    parts = [
        _pack_gguf_string(key),
        struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING, len(items)),
    ]
    for item in items:
        parts.append(_pack_gguf_string(item))
    return b"".join(parts)


def _pack_kv_i32_array(key: str, items: list[int]) -> bytes:
    header = _pack_gguf_string(key) + struct.pack(
        "<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_INT32, len(items)
    )
    return header + struct.pack(f"<{len(items)}i", *items)


def _permute_neox_to_ggml_norm(arr: np.ndarray, n_heads: int) -> np.ndarray:
    """Permute HF half-split (`neox`) Q/K rows into llama.cpp `GGML_ROPE_TYPE_NORM` layout."""
    head_dim = arr.shape[0] // n_heads
    if head_dim < 2 or head_dim % 2 != 0:
        return arr
    return (
        arr.reshape(n_heads, 2, head_dim // 2, *arr.shape[1:])
        .swapaxes(1, 2)
        .reshape(arr.shape)
    )


def _pad_to_alignment(offset: int, alignment: int = GGUF_ALIGNMENT) -> int:
    rem = offset % alignment
    return 0 if rem == 0 else alignment - rem


def _is_llama_gguf_compatible(spec: ArchitectureSpec) -> bool:
    """True when `spec` maps 1-to-1 to llama.cpp's standard `llama` GGUF architecture."""
    if spec.pos_encoding.type != "rope" or spec.final_norm.type != "rms_norm":
        return False
    if spec.embed_scale is not None:
        return False
    blocks = [blk for _, _, blk in spec.iter_blocks()]
    if not blocks:
        return False
    first_mixer = blocks[0].mixer
    first_ffn = blocks[0].ffn
    if not isinstance(first_mixer, AttentionMixer) or not isinstance(first_ffn, DenseFfn):
        return False
    for blk in blocks:
        if blk.norm_position != "pre" or blk.norm.type != "rms_norm":
            return False
        if not isinstance(blk.mixer, AttentionMixer) or not isinstance(blk.ffn, DenseFfn):
            return False
        if blk.mixer.bias or blk.mixer.qk_norm or blk.mixer.sliding_window is not None:
            return False
        if blk.ffn.bias or blk.ffn.activation != "swiglu":
            return False
        if (
            blk.mixer.n_heads != first_mixer.n_heads
            or blk.mixer.n_kv_heads != first_mixer.n_kv_heads
            or blk.mixer.resolved_head_dim(spec.d_model)
            != first_mixer.resolved_head_dim(spec.d_model)
            or blk.ffn.intermediate_size != first_ffn.intermediate_size
        ):
            return False
    return True


def _map_mold_tensor_to_llama_gguf(name: str) -> str:
    if name == "tok_emb.weight":
        return "token_embd.weight"
    if name == "final_norm.weight":
        return "output_norm.weight"
    if name == "lm_head.weight":
        return "output.weight"
    m = _MOLD_BLOCK_RE.match(name)
    if not m:
        return name
    idx, rest = m.group(1), m.group(2)
    mapping = {
        "norm1.weight": f"blk.{idx}.attn_norm.weight",
        "norm2.weight": f"blk.{idx}.ffn_norm.weight",
        "mixer.q_proj.weight": f"blk.{idx}.attn_q.weight",
        "mixer.k_proj.weight": f"blk.{idx}.attn_k.weight",
        "mixer.v_proj.weight": f"blk.{idx}.attn_v.weight",
        "mixer.o_proj.weight": f"blk.{idx}.attn_output.weight",
        "mixer.q_norm.weight": f"blk.{idx}.attn_q_norm.weight",
        "mixer.k_norm.weight": f"blk.{idx}.attn_k_norm.weight",
        "ffn.gate_proj.weight": f"blk.{idx}.ffn_gate.weight",
        "ffn.up_proj.weight": f"blk.{idx}.ffn_up.weight",
        "ffn.down_proj.weight": f"blk.{idx}.ffn_down.weight",
    }
    return mapping.get(rest, name)


def _quantize_q8_0(arr: np.ndarray) -> bytes:
    """Quantize a float array into GGML Q8_0 blocks (fp16 scale + 32x int8 = 34 B / block)."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, Q8_0_BLOCK_SIZE)
    max_abs = np.max(np.abs(flat), axis=1, keepdims=True)
    scales = (max_abs / 127.0).astype(np.float16)
    inv_scales = np.where(scales.astype(np.float32) > 0.0, 1.0 / scales.astype(np.float32), 0.0)
    quants = np.clip(np.rint(flat * inv_scales), -127, 127).astype(np.int8)

    # Pack each block as 2-byte fp16 scale followed by 32 int8 bytes
    n_blocks = flat.shape[0]
    out = np.empty((n_blocks, 34), dtype=np.uint8)
    out[:, :2] = scales.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:] = quants.view(np.uint8)
    return out.tobytes()


def _extract_tokenizer_gguf_kv(tok_path: Path) -> list[bytes]:
    """Emit llama.cpp-compatible `tokenizer.ggml.*` metadata (tokens, merges, types, specials)."""
    if not tok_path.is_file():
        return []
    try:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tok_path))
        raw_json = json.loads(tok_path.read_text(encoding="utf-8"))
        vocab = tok.get_vocab()
        if not vocab:
            return []
        size = max(vocab.values()) + 1
        tokens = [""] * size
        for piece, idx in vocab.items():
            if 0 <= idx < size:
                tokens[idx] = piece

        # Token types: 1 = NORMAL, 3 = CONTROL (special tokens) per llama.cpp GGUF spec
        token_types = [1] * size
        for added in raw_json.get("added_tokens", []):
            if isinstance(added, dict) and added.get("special"):
                tid = added.get("id")
                if isinstance(tid, int) and 0 <= tid < size:
                    token_types[tid] = 3

        entries = [
            _pack_kv_str("tokenizer.ggml.model", "gpt2"),
            _pack_kv_str("tokenizer.ggml.pre", "default"),
            _pack_kv_str_array("tokenizer.ggml.tokens", tokens),
            _pack_kv_i32_array("tokenizer.ggml.token_type", token_types),
        ]

        raw_merges = raw_json.get("model", {}).get("merges", [])
        merges: list[str] = []
        for entry in raw_merges:
            if isinstance(entry, str):
                merges.append(entry)
            elif isinstance(entry, list) and len(entry) == 2:
                merges.append(f"{entry[0]} {entry[1]}")
        if merges:
            entries.append(_pack_kv_str_array("tokenizer.ggml.merges", merges))

        eos_tid: int | None = None
        for key, candidates in (
            ("tokenizer.ggml.bos_token_id", ("<|bos|>", "<s>", "<|begin_of_text|>")),
            (
                "tokenizer.ggml.eos_token_id",
                ("<|eos|>", "</s>", "<|endoftext|>", "<|end_of_text|>"),
            ),
            ("tokenizer.ggml.padding_token_id", ("<|pad|>", "<pad>")),
        ):
            for sym in candidates:
                tid = tok.token_to_id(sym)
                if tid is not None:
                    entries.append(_pack_kv_u32(key, int(tid)))
                    if key == "tokenizer.ggml.eos_token_id":
                        eos_tid = int(tid)
                    break

        # Emit EOT token ID so llama.cpp marks end-of-turn cleanly in chat sessions
        eot_tid: int | None = None
        for sym in ("<|eot_id|>", "<|im_end|>", "<|eot|>"):
            tid = tok.token_to_id(sym)
            if tid is not None:
                eot_tid = int(tid)
                break
        if eot_tid is None and eos_tid is not None:
            eot_tid = eos_tid
        if eot_tid is not None:
            entries.append(_pack_kv_u32("tokenizer.ggml.eot_token_id", eot_tid))

        # Match Mold's Byte-Level BPE training/inference convention (no implicit BOS/EOS prefix)
        entries.append(_pack_kv_bool("tokenizer.ggml.add_bos_token", False))
        entries.append(_pack_kv_bool("tokenizer.ggml.add_eos_token", False))
        return entries
    except Exception:  # noqa: BLE001
        return []


def _resolve_chat_template(checkpoint_dir: Path, override: str | None) -> str | None:
    """Resolve Jinja2 chat template from explicit override, checkpoint file, or HF config."""
    if override is not None:
        stripped = override.strip()
        if not stripped:
            return None
        if stripped.lower() == "default":
            return DEFAULT_MOLD_CHAT_TEMPLATE
        maybe_path = Path(stripped)
        if maybe_path.is_file():
            return maybe_path.read_text(encoding="utf-8")
        return override

    jinja_file = checkpoint_dir / "chat_template.jinja"
    if jinja_file.is_file():
        content = jinja_file.read_text(encoding="utf-8").strip()
        if content:
            return content

    tok_cfg = checkpoint_dir / "tokenizer_config.json"
    if tok_cfg.is_file():
        try:
            data = json.loads(tok_cfg.read_text(encoding="utf-8"))
            tmpl = data.get("chat_template")
            if isinstance(tmpl, str) and tmpl.strip():
                return tmpl
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            pass
    return None


def export_gguf(
    checkpoint_dir: str | Path,
    output_path: str | Path,
    dtype: Literal["f16", "f32", "q8_0"] = "f16",
    chat_template: str | None = None,
) -> ExportArtifact:
    """Write a spec-compliant GGUF v3 binary file directly from a Mold checkpoint."""
    src = Path(checkpoint_dir)
    for required in ("config.json", "model.safetensors"):
        if not (src / required).is_file():
            raise FileNotFoundError(f"Checkpoint is missing required file '{required}': {src}")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    spec = ArchitectureSpec.from_json_file(src / "config.json")
    llama_compat = _is_llama_gguf_compatible(spec)
    first_llama_mixer: AttentionMixer | None = None
    if llama_compat:
        blk0 = next(spec.iter_blocks())[2]
        assert isinstance(blk0.mixer, AttentionMixer)
        first_llama_mixer = blk0.mixer

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []
    with safe_open(str(src / "model.safetensors"), framework="numpy") as f:
        all_keys = sorted(f.keys())
        key_set = set(all_keys)
        for orig_name in all_keys:
            arr = f.get_tensor(orig_name)
            if llama_compat:
                # safetensors save_model deduplicates tied weights under lm_head.weight;
                # llama.cpp requires the shared table to be stored as `token_embd.weight`.
                if (
                    spec.tie_word_embeddings
                    and orig_name == "lm_head.weight"
                    and "tok_emb.weight" not in key_set
                ):
                    gguf_name = "token_embd.weight"
                else:
                    gguf_name = _map_mold_tensor_to_llama_gguf(orig_name)
                # llama.cpp LLM_ARCH_LLAMA uses GGML_ROPE_TYPE_NORM (interleaved):
                # permute HF half-split (`neox`) Q/K rows into GGML norm order.
                if (
                    spec.pos_encoding.rope_style == "neox"
                    and first_llama_mixer is not None
                    and arr.ndim == 2
                ):
                    if gguf_name.endswith(".attn_q.weight"):
                        arr = _permute_neox_to_ggml_norm(arr, first_llama_mixer.n_heads)
                    elif gguf_name.endswith(".attn_k.weight"):
                        arr = _permute_neox_to_ggml_norm(arr, first_llama_mixer.n_kv_heads)
            else:
                gguf_name = orig_name
            shape = tuple(int(d) for d in arr.shape)
            if dtype == "q8_0" and arr.ndim >= 2 and shape[-1] % Q8_0_BLOCK_SIZE == 0:
                t_type = GGML_TYPE_Q8_0
                raw_bytes = _quantize_q8_0(arr)
            elif dtype == "f16" and arr.ndim >= 2:
                t_type = GGML_TYPE_F16
                raw_bytes = arr.astype(np.float16, copy=False).tobytes()
            else:
                t_type = GGML_TYPE_F32
                raw_bytes = arr.astype(np.float32, copy=False).tobytes()
            tensors.append((gguf_name, shape, t_type, raw_bytes))

    if llama_compat:
        first_blk = next(spec.iter_blocks())[2]
        assert isinstance(first_blk.mixer, AttentionMixer)
        assert isinstance(first_blk.ffn, DenseFfn)
        head_dim = first_blk.mixer.resolved_head_dim(spec.d_model)
        kv_entries = [
            _pack_kv_str("general.architecture", "llama"),
            _pack_kv_str("general.name", spec.name),
            _pack_kv_u32("llama.vocab_size", spec.vocab_size),
            _pack_kv_u32("llama.context_length", spec.max_seq_len),
            _pack_kv_u32("llama.embedding_length", spec.d_model),
            _pack_kv_u32("llama.block_count", spec.total_layers),
            _pack_kv_u32("llama.feed_forward_length", first_blk.ffn.intermediate_size),
            _pack_kv_u32("llama.attention.head_count", first_blk.mixer.n_heads),
            _pack_kv_u32("llama.attention.head_count_kv", first_blk.mixer.n_kv_heads),
            _pack_kv_f32("llama.attention.layer_norm_rms_epsilon", float(spec.final_norm.eps)),
            _pack_kv_f32("llama.rope.freq_base", float(spec.pos_encoding.rope_theta)),
            _pack_kv_u32("llama.rope.dimension_count", head_dim),
        ]
    else:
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

    kv_entries.extend(_extract_tokenizer_gguf_kv(src / "tokenizer.json"))
    resolved_template = _resolve_chat_template(src, chat_template)
    if resolved_template is not None:
        kv_entries.append(_pack_kv_str("tokenizer.chat_template", resolved_template))

    header = bytearray()
    header.extend(GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kv_entries)))
    for kv in kv_entries:
        header.extend(kv)

    # Tensor info table with aligned data offsets
    data_offset = 0
    tensor_blobs: list[bytes] = []
    for name, shape, t_type, raw_bytes in tensors:
        header.extend(_pack_gguf_string(name))
        header.extend(struct.pack("<I", len(shape)))
        # GGUF stores dimensions in inner-to-outer order (reversed vs PyTorch row-major)
        for dim in reversed(shape):
            header.extend(struct.pack("<Q", dim))
        header.extend(struct.pack("<IQ", t_type, data_offset))
        pad = _pad_to_alignment(len(raw_bytes))
        tensor_blobs.append(raw_bytes + (b"\x00" * pad))
        data_offset += len(raw_bytes) + pad

    header_pad = _pad_to_alignment(len(header))
    header.extend(b"\x00" * header_pad)

    with out.open("wb") as fh:
        fh.write(header)
        for blob in tensor_blobs:
            fh.write(blob)

    fmt_map: dict[str, Literal["gguf_f16", "gguf_f32", "gguf_q8_0"]] = {
        "f16": "gguf_f16",
        "f32": "gguf_f32",
        "q8_0": "gguf_q8_0",
    }
    return ExportArtifact(
        format=fmt_map[dtype],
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

    def _read_value(vtype: int, key: str) -> Any:
        nonlocal pos
        if vtype == GGUF_TYPE_STRING:
            return _read_str()
        if vtype == GGUF_TYPE_UINT32:
            (val,) = struct.unpack_from("<I", raw, pos)
            pos += 4
            return val
        if vtype == GGUF_TYPE_INT32:
            (val,) = struct.unpack_from("<i", raw, pos)
            pos += 4
            return val
        if vtype == GGUF_TYPE_FLOAT32:
            (val,) = struct.unpack_from("<f", raw, pos)
            pos += 4
            return val
        if vtype == GGUF_TYPE_BOOL:
            (val,) = struct.unpack_from("<B", raw, pos)
            pos += 1
            return bool(val)
        if vtype == GGUF_TYPE_ARRAY:
            elem_type, count = struct.unpack_from("<IQ", raw, pos)
            pos += 12
            return [_read_value(elem_type, key) for _ in range(count)]
        raise ValueError(f"Unsupported GGUF metadata type {vtype} for key '{key}'")

    for _ in range(kv_count):
        key = _read_str()
        (vtype,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        metadata[key] = _read_value(vtype, key)

    tensor_names: list[str] = []
    for _ in range(tensor_count):
        tname = _read_str()
        (n_dims,) = struct.unpack_from("<I", raw, pos)
        pos += 4 + 8 * n_dims + 12  # dims (u64*n) + ggml_type (u32) + offset (u64)
        tensor_names.append(tname)

    return {
        "version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "metadata": metadata,
        "tensor_names": tensor_names,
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
