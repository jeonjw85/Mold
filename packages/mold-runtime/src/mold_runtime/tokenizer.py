"""Byte-Level BPE Tokenizer trainer and fertility/compression inspector."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

SPECIAL_TOKENS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>"]
PAD_TOKEN = "<|pad|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
UNK_TOKEN = "<|unk|>"
MIN_BPE_VOCAB_SIZE = 260  # 256 ByteLevel alphabet + 4 special tokens


class TokenizerManifest(BaseModel):
    vocab_size: int
    actual_vocab_size: int
    special_tokens: list[str]
    bos_token_id: int
    eos_token_id: int
    pad_token_id: int
    tokenizer_path: str
    sha256: str


class TokenPiece(BaseModel):
    id: int
    text: str
    raw_token: str
    byte_len: int


class TokenizeInspection(BaseModel):
    text: str
    token_count: int
    char_count: int
    byte_count: int
    word_count: int
    fertility: float
    bytes_per_token: float
    chars_per_token: float
    pieces: list[TokenPiece]


def iter_corpus_texts(paths: list[Path]) -> Iterable[str]:
    """Stream text documents from `.txt` or `.jsonl` files, skipping malformed JSON lines."""
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Corpus file not found: {path}")
        if path.suffix.lower() == ".jsonl":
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
                    text = obj.get("text") or obj.get("content") or ""
                    if text:
                        yield str(text)
        else:
            raw = path.read_text(encoding="utf-8", errors="replace")
            # Split into paragraph/document chunks so BPE & sharding work cleanly
            for chunk in raw.split("\n\n"):
                chunk = chunk.strip()
                if chunk:
                    yield chunk


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def train_bpe_tokenizer(
    texts: Iterable[str],
    output_dir: str | Path,
    vocab_size: int = 4096,
    min_frequency: int = 2,
) -> tuple[Tokenizer, TokenizerManifest]:
    """Train a Byte-Level BPE tokenizer and save `tokenizer.json` + `manifest.json`."""
    if vocab_size < MIN_BPE_VOCAB_SIZE:
        raise ValueError(
            f"Byte-Level BPE vocab_size ({vocab_size}) must be at least "
            f"{MIN_BPE_VOCAB_SIZE} (256 byte symbols + special tokens)."
        )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)

    tok_path = out / "tokenizer.json"
    tokenizer.save(str(tok_path))

    manifest = TokenizerManifest(
        vocab_size=vocab_size,
        actual_vocab_size=tokenizer.get_vocab_size(),
        special_tokens=SPECIAL_TOKENS,
        bos_token_id=tokenizer.token_to_id(BOS_TOKEN),
        eos_token_id=tokenizer.token_to_id(EOS_TOKEN),
        pad_token_id=tokenizer.token_to_id(PAD_TOKEN),
        tokenizer_path=str(tok_path.resolve()),
        sha256=_sha256_file(tok_path),
    )
    (out / "manifest.json").write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return tokenizer, manifest


def load_tokenizer(path_or_dir: str | Path) -> Tokenizer:
    path = Path(path_or_dir)
    if path.is_dir():
        path = path / "tokenizer.json"
    if not path.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {path}")
    return Tokenizer.from_file(str(path))


def inspect_tokenization(tokenizer: Tokenizer, text: str) -> TokenizeInspection:
    """Analyze token boundaries, fertility (tokens/word), and byte compression."""
    enc = tokenizer.encode(text)
    ids = enc.ids
    raw_tokens = enc.tokens

    pieces: list[TokenPiece] = []
    for tok_id, raw in zip(ids, raw_tokens, strict=True):
        decoded = tokenizer.decode([tok_id], skip_special_tokens=False)
        pieces.append(
            TokenPiece(
                id=tok_id,
                text=decoded,
                raw_token=raw,
                byte_len=len(decoded.encode("utf-8")),
            )
        )

    token_count = len(ids)
    char_count = len(text)
    byte_count = len(text.encode("utf-8"))
    words = text.split()
    word_count = len(words)

    fertility = token_count / word_count if word_count > 0 else 0.0
    bytes_per_token = byte_count / token_count if token_count > 0 else 0.0
    chars_per_token = char_count / token_count if token_count > 0 else 0.0

    return TokenizeInspection(
        text=text,
        token_count=token_count,
        char_count=char_count,
        byte_count=byte_count,
        word_count=word_count,
        fertility=round(fertility, 3),
        bytes_per_token=round(bytes_per_token, 3),
        chars_per_token=round(chars_per_token, 3),
        pieces=pieces,
    )
