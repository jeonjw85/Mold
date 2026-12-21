"""Exact static math for LLM parameter count, FLOPs, VRAM, KV cache, and scaling laws.

All parameter formulas match `mold_core.codegen.pytorch` 1-to-1 and are cross-verified
against `torch.device("meta")` instantiation in `tests/test_codegen_meta_verify.py`.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from mold_core.analyzer.hardware import HARDWARE_PROFILES, HardwareProfile
from mold_core.ir.architecture import (
    ArchitectureSpec,
    AttentionMixer,
    DenseFfn,
    MlaMixer,
    MoEFfn,
    NormConfig,
    SsmMixer,
)

GIB = 1024**3
MIB = 1024**2


class ParallelismConfig(BaseModel):
    dp: int = Field(default=1, ge=1)
    tp: int = Field(default=1, ge=1)
    zero_stage: Literal[0, 1, 2, 3] = 0

    @property
    def total_devices(self) -> int:
        return self.dp * self.tp


class TrainingSimConfig(BaseModel):
    precision: Literal["fp32", "bf16", "fp16"] = "bf16"
    optimizer: Literal["adamw", "adamw_8bit", "sgd"] = "adamw"
    micro_batch_size: int = Field(default=4, ge=1)
    seq_len: int | None = Field(default=None, gt=0)
    grad_accum_steps: int = Field(default=1, ge=1)
    activation_checkpointing: Literal["none", "selective", "full"] = "selective"
    flash_attention: bool = True
    parallelism: ParallelismConfig = Field(default_factory=ParallelismConfig)
    total_tokens: int | None = Field(default=None, gt=0)
    mfu: float = Field(default=0.35, gt=0.0, le=1.0)
    hardware_ids: list[str] | None = None

    @field_validator("hardware_ids")
    @classmethod
    def _validate_hardware_ids(cls, val: list[str] | None) -> list[str] | None:
        if val is None:
            return None
        unknown = [pid for pid in val if pid not in HARDWARE_PROFILES]
        if unknown:
            raise ValueError(
                f"Unknown hardware profile(s): {', '.join(unknown)}. "
                f"Available: {', '.join(sorted(HARDWARE_PROFILES))}"
            )
        return val

    @property
    def param_bytes(self) -> int:
        return 4 if self.precision == "fp32" else 2


class ParameterBreakdown(BaseModel):
    token_embedding: int
    pos_embedding: int
    attention: int
    mla: int
    ssm: int
    ffn_dense: int
    ffn_moe_router: int
    ffn_moe_routed_total: int
    ffn_moe_routed_active: int
    ffn_moe_shared: int
    norms: int
    lm_head: int
    tied_embeddings: bool
    total_params: int
    active_params: int
    non_embedding_params: int
    active_non_embedding_params: int


class FlopsBreakdown(BaseModel):
    seq_len: int
    linear_fwd_flops_per_token: float
    attention_quad_fwd_flops_per_token: float
    ssm_scan_fwd_flops_per_token: float
    lm_head_fwd_flops_per_token: float
    total_fwd_flops_per_token: float
    total_train_flops_per_token: float
    naive_6n_flops_per_token: float
    exact_to_6n_ratio: float


class MemoryBreakdown(BaseModel):
    weights_bytes: int
    gradients_bytes: int
    optimizer_bytes: int
    activations_bytes: int
    logits_buffer_bytes: int
    runtime_overhead_bytes: int
    total_training_bytes: int
    kv_cache_bytes_per_token: int
    kv_cache_bytes_at_seq_len: int
    ssm_state_bytes: int
    inference_weights_bytes: int
    total_inference_bytes_at_seq_len: int

    @property
    def total_training_gib(self) -> float:
        return self.total_training_bytes / GIB

    @property
    def total_inference_gib(self) -> float:
        return self.total_inference_bytes_at_seq_len / GIB


class ScalingEstimate(BaseModel):
    chinchilla_optimal_tokens: int
    overtrained_100x_tokens: int
    configured_tokens: int
    tokens_per_active_param: float
    total_training_flops: float


class HardwareFit(BaseModel):
    profile: HardwareProfile
    num_devices: int
    fits_training: bool
    fits_inference: bool
    training_vram_pct: float
    inference_vram_pct: float
    estimated_tokens_per_sec: float
    estimated_train_hours: float
    estimated_cloud_cost_usd: float | None = None


class ContextSweepPoint(BaseModel):
    seq_len: int
    kv_cache_bytes: int
    ssm_state_bytes: int
    total_inference_bytes: int
    total_training_bytes: int
    attention_quad_share_pct: float
    exact_to_6n_ratio: float


def _norm_params(norm: NormConfig, dim: int) -> int:
    if norm.type == "rms_norm":
        return dim
    return dim * 2 if norm.bias else dim


def _single_ffn_params(d_model: int, inter: int, is_gated: bool, bias: bool) -> int:
    if is_gated:
        # gate_proj (d->inter), up_proj (d->inter), down_proj (inter->d)
        weights = 3 * d_model * inter
        biases = (2 * inter + d_model) if bias else 0
        return weights + biases
    # up_proj (d->inter), down_proj (inter->d)
    weights = 2 * d_model * inter
    biases = (inter + d_model) if bias else 0
    return weights + biases


def _single_ffn_fwd_flops_per_token(d_model: int, inter: int, is_gated: bool) -> float:
    return float((6 if is_gated else 4) * d_model * inter)


def compute_parameters(spec: ArchitectureSpec) -> ParameterBreakdown:
    d = spec.d_model
    token_embedding = spec.vocab_size * d
    pos_embedding = (
        spec.max_seq_len * d if spec.pos_encoding.type == "learned_abs" else 0
    )

    attention = 0
    mla = 0
    ssm = 0
    ffn_dense = 0
    ffn_moe_router = 0
    ffn_moe_routed_total = 0
    ffn_moe_routed_active = 0
    ffn_moe_shared = 0
    norms = _norm_params(spec.final_norm, d)

    for _, _, block in spec.iter_blocks():
        # Two block norms: pre/post mixer norm + pre/post FFN norm
        norms += 2 * _norm_params(block.norm, d)

        mixer = block.mixer
        if isinstance(mixer, AttentionMixer):
            hd = mixer.resolved_head_dim(d)
            q_dim = mixer.n_heads * hd
            kv_dim = mixer.n_kv_heads * hd
            # Q, K, V, O projections
            attention += d * q_dim + d * kv_dim + d * kv_dim + q_dim * d
            if mixer.bias:
                attention += q_dim + kv_dim + kv_dim + d
            if mixer.qk_norm:
                norms += 2 * hd
        elif isinstance(mixer, MlaMixer):
            qk_dim = mixer.qk_head_dim
            # Q projection (optional LoRA compression)
            if mixer.q_lora_rank is None:
                mla += d * (mixer.n_heads * qk_dim) + (
                    (mixer.n_heads * qk_dim) if mixer.bias else 0
                )
            else:
                mla += d * mixer.q_lora_rank + (mixer.q_lora_rank if mixer.bias else 0)
                norms += mixer.q_lora_rank  # q_a_norm (RMSNorm)
                mla += mixer.q_lora_rank * (mixer.n_heads * qk_dim)
            # KV compression + decoupled RoPE key + decompression
            kv_a_out = mixer.kv_lora_rank + mixer.qk_rope_head_dim
            mla += d * kv_a_out + (kv_a_out if mixer.bias else 0)
            norms += mixer.kv_lora_rank  # kv_a_norm (RMSNorm)
            kv_expand = mixer.n_heads * (mixer.qk_nope_head_dim + mixer.v_head_dim)
            mla += mixer.kv_lora_rank * kv_expand
            # Output projection
            mla += (mixer.n_heads * mixer.v_head_dim) * d + (d if mixer.bias else 0)
        elif isinstance(mixer, SsmMixer):
            d_inner = mixer.resolved_d_inner(d)
            dt_rank = mixer.resolved_dt_rank(d)
            # in_proj: d -> 2*d_inner
            ssm += d * (2 * d_inner) + ((2 * d_inner) if mixer.bias else 0)
            # depthwise conv1d: (d_inner, 1, d_conv) + bias (d_inner)
            ssm += d_inner * mixer.d_conv + d_inner
            # x_proj: d_inner -> dt_rank + 2*d_state (no bias)
            ssm += d_inner * (dt_rank + 2 * mixer.d_state)
            # dt_proj: dt_rank -> d_inner + bias
            ssm += dt_rank * d_inner + d_inner
            # A_log: (d_inner, d_state), D: (d_inner,)
            ssm += d_inner * mixer.d_state + d_inner
            # out_proj: d_inner -> d
            ssm += d_inner * d + (d if mixer.bias else 0)

        ffn = block.ffn
        if isinstance(ffn, DenseFfn):
            ffn_dense += _single_ffn_params(d, ffn.intermediate_size, ffn.is_gated, ffn.bias)
        elif isinstance(ffn, MoEFfn):
            ffn_moe_router += d * ffn.num_experts
            one_expert = _single_ffn_params(d, ffn.intermediate_size, ffn.is_gated, ffn.bias)
            ffn_moe_routed_total += ffn.num_experts * one_expert
            effective_k = min(ffn.top_k, ffn.num_experts)
            ffn_moe_routed_active += effective_k * one_expert
            if ffn.num_shared_experts > 0:
                shared_one = _single_ffn_params(
                    d, ffn.resolved_shared_intermediate(), ffn.is_gated, ffn.bias
                )
                ffn_moe_shared += ffn.num_shared_experts * shared_one

    lm_head = 0 if spec.tie_word_embeddings else spec.vocab_size * d

    total_params = (
        token_embedding
        + pos_embedding
        + attention
        + mla
        + ssm
        + ffn_dense
        + ffn_moe_router
        + ffn_moe_routed_total
        + ffn_moe_shared
        + norms
        + lm_head
    )
    active_params = total_params - (ffn_moe_routed_total - ffn_moe_routed_active)
    # Exclude token/pos embeddings AND unembedding lm_head for consistent Chinchilla accounting
    non_embedding_params = total_params - token_embedding - pos_embedding - lm_head
    active_non_embedding_params = active_params - token_embedding - pos_embedding - lm_head

    return ParameterBreakdown(
        token_embedding=token_embedding,
        pos_embedding=pos_embedding,
        attention=attention,
        mla=mla,
        ssm=ssm,
        ffn_dense=ffn_dense,
        ffn_moe_router=ffn_moe_router,
        ffn_moe_routed_total=ffn_moe_routed_total,
        ffn_moe_routed_active=ffn_moe_routed_active,
        ffn_moe_shared=ffn_moe_shared,
        norms=norms,
        lm_head=lm_head,
        tied_embeddings=spec.tie_word_embeddings,
        total_params=total_params,
        active_params=active_params,
        non_embedding_params=non_embedding_params,
        active_non_embedding_params=active_non_embedding_params,
    )


def compute_flops(
    spec: ArchitectureSpec,
    params: ParameterBreakdown,
    sim: TrainingSimConfig,
) -> FlopsBreakdown:
    d = spec.d_model
    seq_len = sim.seq_len or spec.max_seq_len

    linear_fwd = 0.0
    attn_quad_fwd = 0.0
    ssm_scan_fwd = 0.0

    for _, _, block in spec.iter_blocks():
        mixer = block.mixer
        if isinstance(mixer, AttentionMixer):
            hd = mixer.resolved_head_dim(d)
            q_dim = mixer.n_heads * hd
            kv_dim = mixer.n_kv_heads * hd
            # 2 * in * out per projection (Q, K, V, O)
            linear_fwd += 2.0 * (d * q_dim + 2 * d * kv_dim + q_dim * d)
            # Exact causal active pairs averaged per token:
            # full causal: L*(L+1)/2 pairs -> avg (L+1)/2 keys per query token.
            # sliding window W < L: (W*L - W*(W-1)/2) pairs / L.
            w = mixer.sliding_window
            if w is not None and w < seq_len:
                avg_keys = (w * seq_len - w * (w - 1) / 2.0) / seq_len
            else:
                avg_keys = (seq_len + 1) / 2.0
            # Q@K^T (2*hd) + P@V (2*hd) = 4 * hd per active key per head
            attn_quad_fwd += 4.0 * avg_keys * mixer.n_heads * hd
        elif isinstance(mixer, MlaMixer):
            qk_dim = mixer.qk_head_dim
            if mixer.q_lora_rank is None:
                linear_fwd += 2.0 * d * (mixer.n_heads * qk_dim)
            else:
                linear_fwd += 2.0 * (
                    d * mixer.q_lora_rank + mixer.q_lora_rank * (mixer.n_heads * qk_dim)
                )
            kv_a_out = mixer.kv_lora_rank + mixer.qk_rope_head_dim
            linear_fwd += 2.0 * (
                d * kv_a_out
                + mixer.kv_lora_rank * (mixer.n_heads * (mixer.qk_nope_head_dim + mixer.v_head_dim))
                + (mixer.n_heads * mixer.v_head_dim) * d
            )
            avg_keys = (seq_len + 1) / 2.0
            # Q@K^T uses qk_dim, P@V uses v_head_dim
            attn_quad_fwd += 2.0 * avg_keys * mixer.n_heads * (qk_dim + mixer.v_head_dim)
        elif isinstance(mixer, SsmMixer):
            d_inner = mixer.resolved_d_inner(d)
            dt_rank = mixer.resolved_dt_rank(d)
            linear_fwd += 2.0 * (
                d * (2 * d_inner)
                + d_inner * (dt_rank + 2 * mixer.d_state)
                + dt_rank * d_inner
                + d_inner * d
            )
            # Depthwise conv + selective scan recurrence (~9 * d_inner * d_state per token)
            ssm_scan_fwd += 2.0 * d_inner * mixer.d_conv + 9.0 * d_inner * mixer.d_state

        ffn = block.ffn
        if isinstance(ffn, DenseFfn):
            linear_fwd += _single_ffn_fwd_flops_per_token(d, ffn.intermediate_size, ffn.is_gated)
        elif isinstance(ffn, MoEFfn):
            linear_fwd += 2.0 * d * ffn.num_experts  # Router matmul
            effective_k = min(ffn.top_k, ffn.num_experts)
            linear_fwd += effective_k * _single_ffn_fwd_flops_per_token(
                d, ffn.intermediate_size, ffn.is_gated
            )
            if ffn.num_shared_experts > 0:
                linear_fwd += ffn.num_shared_experts * _single_ffn_fwd_flops_per_token(
                    d, ffn.resolved_shared_intermediate(), ffn.is_gated
                )

    lm_head_fwd = float(2 * d * spec.vocab_size)
    total_fwd = linear_fwd + attn_quad_fwd + ssm_scan_fwd + lm_head_fwd

    # Training pass: Forward (1x) + Backward (2x) = 3x; Full activation ckpt adds 1x recompute = 4x
    train_mult = 4.0 if sim.activation_checkpointing == "full" else 3.0
    total_train = train_mult * total_fwd

    naive_6n = float(6 * params.active_non_embedding_params)
    ratio = total_train / naive_6n if naive_6n > 0 else 0.0

    return FlopsBreakdown(
        seq_len=seq_len,
        linear_fwd_flops_per_token=linear_fwd,
        attention_quad_fwd_flops_per_token=attn_quad_fwd,
        ssm_scan_fwd_flops_per_token=ssm_scan_fwd,
        lm_head_fwd_flops_per_token=lm_head_fwd,
        total_fwd_flops_per_token=total_fwd,
        total_train_flops_per_token=total_train,
        naive_6n_flops_per_token=naive_6n,
        exact_to_6n_ratio=ratio,
    )


def _optimizer_bytes_per_param(precision: str, optimizer: str) -> int:
    mixed = precision in ("bf16", "fp16")
    if optimizer == "adamw":
        # Mixed precision keeps FP32 master weights (4B) + m (4B) + v (4B) = 12B
        return 12 if mixed else 8
    if optimizer == "adamw_8bit":
        return 6 if mixed else 2
    # SGD with momentum
    return 8 if mixed else 4


def compute_memory(
    spec: ArchitectureSpec,
    params: ParameterBreakdown,
    sim: TrainingSimConfig,
) -> MemoryBreakdown:
    d = spec.d_model
    seq_len = sim.seq_len or spec.max_seq_len
    bsz = sim.micro_batch_size
    p_bytes = sim.param_bytes
    par = sim.parallelism

    # Model state sharding per GPU
    total_weights = params.total_params * p_bytes
    total_grads = params.total_params * p_bytes
    total_opt = params.total_params * _optimizer_bytes_per_param(sim.precision, sim.optimizer)

    weights_bytes = total_weights // (par.tp * (par.dp if par.zero_stage == 3 else 1))
    gradients_bytes = total_grads // (par.tp * (par.dp if par.zero_stage >= 2 else 1))
    optimizer_bytes = total_opt // (par.tp * (par.dp if par.zero_stage >= 1 else 1))

    # Activations per layer (analytical Megatron-LM Korthikanti et al. formulation adapted by block)
    layer_act_total = 0
    max_single_layer_act = 0
    kv_per_token = 0
    kv_at_seq_len = 0
    ssm_state = 0

    for _, _, block in spec.iter_blocks():
        # Full activation buffer if this layer keeps all intermediates
        mixer = block.mixer
        mixer_act = 0
        attn_quad_act = 0
        if isinstance(mixer, AttentionMixer):
            hd = mixer.resolved_head_dim(d)
            q_dim = mixer.n_heads * hd
            kv_dim = mixer.n_kv_heads * hd
            # Norm input + Q, K, V, attention output projections
            mixer_act = bsz * seq_len * (2 * d + q_dim + 2 * kv_dim) * p_bytes // par.tp
            if sim.flash_attention:
                # FlashAttention stores logsumexp (FP32) instead of LxL matrix
                attn_quad_act = bsz * mixer.n_heads * seq_len * 4 // par.tp
            else:
                # Standard attention materializes scores + softmax probs (2 * B * H * L^2)
                attn_quad_act = 2 * bsz * mixer.n_heads * seq_len * seq_len * p_bytes // par.tp

            layer_kv_per_tok = 2 * mixer.n_kv_heads * hd * p_bytes
            kv_per_token += layer_kv_per_tok
            eff_len = min(seq_len, mixer.sliding_window) if mixer.sliding_window else seq_len
            kv_at_seq_len += layer_kv_per_tok * eff_len
        elif isinstance(mixer, MlaMixer):
            qk_dim = mixer.qk_head_dim
            q_lat = mixer.q_lora_rank or 0
            q_full = mixer.n_heads * qk_dim
            kv_full = mixer.n_heads * (mixer.qk_nope_head_dim + mixer.v_head_dim)
            # Norm input + compressed latents + decompressed Q/K/V + output
            mixer_act = (
                bsz
                * seq_len
                * (2 * d + q_lat + mixer.kv_lora_rank + q_full + kv_full)
                * p_bytes
                // par.tp
            )
            if sim.flash_attention:
                attn_quad_act = bsz * mixer.n_heads * seq_len * 4 // par.tp
            else:
                attn_quad_act = 2 * bsz * mixer.n_heads * seq_len * seq_len * p_bytes // par.tp
            # DeepSeek MLA caches ONLY compressed c_KV + shared k_pe!
            layer_kv_per_tok = (mixer.kv_lora_rank + mixer.qk_rope_head_dim) * p_bytes
            kv_per_token += layer_kv_per_tok
            kv_at_seq_len += layer_kv_per_tok * seq_len
        elif isinstance(mixer, SsmMixer):
            d_inner = mixer.resolved_d_inner(d)
            dt_rank = mixer.resolved_dt_rank(d)
            # Input, projected x/z, conv out, dt/B/C, scan output
            mixer_act = (
                bsz * seq_len * (d + 4 * d_inner + dt_rank + 2 * mixer.d_state) * p_bytes // par.tp
            )
            # Constant O(1) recurrent state + conv ring buffer per layer
            ssm_state += d_inner * (mixer.d_state + max(0, mixer.d_conv - 1)) * p_bytes

        ffn = block.ffn
        if isinstance(ffn, DenseFfn):
            mult = 3 if ffn.is_gated else 2
            ffn_act = bsz * seq_len * (d + mult * ffn.intermediate_size) * p_bytes // par.tp
        else:
            effective_k = min(ffn.top_k, ffn.num_experts)
            mult = 3 if ffn.is_gated else 2
            routed_inter = effective_k * ffn.intermediate_size
            shared_inter = ffn.num_shared_experts * ffn.resolved_shared_intermediate()
            ffn_act = (
                bsz
                * seq_len
                * (d + ffn.num_experts + mult * (routed_inter + shared_inter))
                * p_bytes
                // par.tp
            )

        full_layer = mixer_act + attn_quad_act + ffn_act
        selective_layer = mixer_act + ffn_act  # Recomputes attention softmax/scores
        max_single_layer_act = max(max_single_layer_act, full_layer)

        if sim.activation_checkpointing == "none":
            layer_act_total += full_layer
        elif sim.activation_checkpointing == "selective":
            layer_act_total += selective_layer
        else:
            # Full checkpointing keeps only block boundary input (B * L * D)
            layer_act_total += bsz * seq_len * d * p_bytes

    if sim.activation_checkpointing == "full":
        # Peak memory includes one recomputed layer during backward
        layer_act_total += max_single_layer_act

    # FP32 logits + cross-entropy loss buffer (significant for large vocabularies)
    logits_buffer_bytes = bsz * seq_len * spec.vocab_size * 4 // par.tp

    subtotal = (
        weights_bytes + gradients_bytes + optimizer_bytes + layer_act_total + logits_buffer_bytes
    )
    runtime_overhead_bytes = max(int(0.5 * GIB), int(subtotal * 0.10))
    total_training_bytes = subtotal + runtime_overhead_bytes

    inference_weights_bytes = total_weights // par.tp
    inference_kv = (kv_at_seq_len + ssm_state) // par.tp
    inference_overhead = max(int(256 * MIB), int((inference_weights_bytes + inference_kv) * 0.08))
    total_inference_bytes = inference_weights_bytes + inference_kv + inference_overhead

    return MemoryBreakdown(
        weights_bytes=weights_bytes,
        gradients_bytes=gradients_bytes,
        optimizer_bytes=optimizer_bytes,
        activations_bytes=layer_act_total,
        logits_buffer_bytes=logits_buffer_bytes,
        runtime_overhead_bytes=runtime_overhead_bytes,
        total_training_bytes=total_training_bytes,
        kv_cache_bytes_per_token=kv_per_token,
        kv_cache_bytes_at_seq_len=kv_at_seq_len,
        ssm_state_bytes=ssm_state,
        inference_weights_bytes=inference_weights_bytes,
        total_inference_bytes_at_seq_len=total_inference_bytes,
    )


def compute_scaling_and_hardware(
    params: ParameterBreakdown,
    flops: FlopsBreakdown,
    memory: MemoryBreakdown,
    sim: TrainingSimConfig,
) -> tuple[ScalingEstimate, list[HardwareFit]]:
    active_non_emb = max(1, params.active_non_embedding_params)
    chinchilla_tokens = 20 * active_non_emb
    overtrained_tokens = 100 * active_non_emb
    configured_tokens = sim.total_tokens or chinchilla_tokens
    total_train_flops = configured_tokens * flops.total_train_flops_per_token

    scaling = ScalingEstimate(
        chinchilla_optimal_tokens=chinchilla_tokens,
        overtrained_100x_tokens=overtrained_tokens,
        configured_tokens=configured_tokens,
        tokens_per_active_param=configured_tokens / active_non_emb,
        total_training_flops=total_train_flops,
    )

    profile_ids = sim.hardware_ids or list(HARDWARE_PROFILES.keys())
    num_devices = sim.parallelism.total_devices
    fits: list[HardwareFit] = []

    for pid in profile_ids:
        profile = HARDWARE_PROFILES[pid]
        usable_bytes = profile.usable_memory_gb * GIB
        peak_tflops = profile.fp32_tflops if sim.precision == "fp32" else profile.bf16_tflops
        effective_flops_per_sec = peak_tflops * 1e12 * sim.mfu * num_devices

        tok_per_sec = (
            effective_flops_per_sec / flops.total_train_flops_per_token
            if flops.total_train_flops_per_token > 0
            else 0.0
        )
        train_hours = (
            (configured_tokens / tok_per_sec) / 3600.0 if tok_per_sec > 0 else float("inf")
        )
        cloud_cost = (
            train_hours * profile.hourly_cloud_usd * num_devices
            if profile.hourly_cloud_usd is not None
            else None
        )

        fits.append(
            HardwareFit(
                profile=profile,
                num_devices=num_devices,
                fits_training=memory.total_training_bytes <= usable_bytes,
                fits_inference=memory.total_inference_bytes_at_seq_len <= usable_bytes,
                training_vram_pct=(memory.total_training_bytes / usable_bytes) * 100.0,
                inference_vram_pct=(memory.total_inference_bytes_at_seq_len / usable_bytes) * 100.0,
                estimated_tokens_per_sec=tok_per_sec,
                estimated_train_hours=train_hours,
                estimated_cloud_cost_usd=cloud_cost,
            )
        )

    return scaling, fits


DEFAULT_SWEEP_LENGTHS = (512, 1024, 2048, 4096, 8192, 16384, 32768)


def compute_context_sweep(
    spec: ArchitectureSpec,
    params: ParameterBreakdown,
    sim: TrainingSimConfig,
    seq_lengths: tuple[int, ...] = DEFAULT_SWEEP_LENGTHS,
) -> list[ContextSweepPoint]:
    """Compute KV/SSM cache, VRAM, and attention O(L^2) FLOPs share across context lengths."""
    points: list[ContextSweepPoint] = []
    for length in seq_lengths:
        sweep_sim = sim.model_copy(update={"seq_len": length})
        fl = compute_flops(spec, params, sweep_sim)
        mem = compute_memory(spec, params, sweep_sim)
        quad_share = (
            (fl.attention_quad_fwd_flops_per_token / fl.total_fwd_flops_per_token) * 100.0
            if fl.total_fwd_flops_per_token > 0
            else 0.0
        )
        points.append(
            ContextSweepPoint(
                seq_len=length,
                kv_cache_bytes=mem.kv_cache_bytes_at_seq_len,
                ssm_state_bytes=mem.ssm_state_bytes,
                total_inference_bytes=mem.total_inference_bytes_at_seq_len,
                total_training_bytes=mem.total_training_bytes,
                attention_quad_share_pct=quad_share,
                exact_to_6n_ratio=fl.exact_to_6n_ratio,
            )
        )
    return points
