from __future__ import annotations

from mold_core import get_preset
from mold_core.analyzer import lint_architecture
from mold_core.ir import AttentionMixer, MlaMixer, MoEFfn, NormConfig, PosEncodingConfig


def _codes(spec) -> set[str]:
    return {d.code for d in lint_architecture(spec)}


def test_llama_preset_is_clean() -> None:
    spec = get_preset("llama-150m")
    diags = lint_architecture(spec)
    assert not any(d.severity == "error" for d in diags)
    assert not any(d.severity == "warning" for d in diags)


def test_gpt2_preset_flags_unpadded_vocab_warning() -> None:
    spec = get_preset("gpt2-124m")
    diags = lint_architecture(spec)
    assert not any(d.severity == "error" for d in diags)
    assert "W001" in {d.code for d in diags}


def test_e001_indivisible_d_model() -> None:
    spec = get_preset("llama-150m")
    mixer = spec.stages[0].blocks[0].mixer
    assert isinstance(mixer, AttentionMixer)
    mixer.head_dim = None
    mixer.n_heads = 10  # 768 % 10 != 0
    mixer.n_kv_heads = 5
    assert "E001" in _codes(spec)


def test_e002_invalid_gqa_grouping() -> None:
    spec = get_preset("llama-150m")
    mixer = spec.stages[0].blocks[0].mixer
    assert isinstance(mixer, AttentionMixer)
    mixer.n_kv_heads = 5  # 12 % 5 != 0
    assert "E002" in _codes(spec)


def test_e003_odd_head_dim_with_rope() -> None:
    spec = get_preset("llama-150m")
    mixer = spec.stages[0].blocks[0].mixer
    assert isinstance(mixer, AttentionMixer)
    mixer.head_dim = 63
    assert "E003" in _codes(spec)


def test_e004_moe_topk_exceeds_experts() -> None:
    spec = get_preset("moe-300m")
    ffn = spec.stages[0].blocks[0].ffn
    assert isinstance(ffn, MoEFfn)
    ffn.top_k = 10
    assert "E004" in _codes(spec)


def test_warnings_rms_bias_and_sliding_window_and_yarn() -> None:
    spec = get_preset("llama-150m")
    spec.final_norm = NormConfig(type="rms_norm", bias=True)
    spec.pos_encoding = PosEncodingConfig(type="learned_abs", yarn_scale=2.0)
    spec.max_seq_len = 8192
    mixer = spec.stages[0].blocks[0].mixer
    assert isinstance(mixer, AttentionMixer)
    mixer.sliding_window = 8192
    codes = _codes(spec)
    assert {"W004", "W005", "W006", "W009"}.issubset(codes)


def test_mla_lint_rules() -> None:
    spec = get_preset("deepseek-mla-300m")
    assert not any(d.severity in ("error", "warning") for d in lint_architecture(spec))

    mixer = spec.stages[0].blocks[0].mixer
    assert isinstance(mixer, MlaMixer)
    mixer.qk_rope_head_dim = 15  # odd -> E005 + non-fast qk_head_dim W011
    mixer.kv_lora_rank = 2000  # larger than 2*12*64=1536 -> W010
    codes = _codes(spec)
    assert {"E005", "W010", "W011"}.issubset(codes)
