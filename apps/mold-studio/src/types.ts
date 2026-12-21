export type NormType = "rms_norm" | "layer_norm";
export type PosEncodingType = "rope" | "learned_abs" | "alibi" | "none";
export type ResidualScaling = "none" | "gpt2" | "mup";
export type ActivationType =
  | "swiglu"
  | "geglu"
  | "geglu_tanh"
  | "gelu"
  | "gelu_tanh"
  | "relu"
  | "silu";

export interface NormConfig {
  type: NormType;
  eps: number;
  bias: boolean;
}

export type RopeStyle = "interleaved" | "neox";

export interface PosEncodingConfig {
  type: PosEncodingType;
  rope_theta: number;
  yarn_scale: number;
  rope_style?: RopeStyle;
}

export interface InitConfig {
  std: number;
  residual_scaling: ResidualScaling;
}

export interface AttentionMixer {
  type: "attention";
  n_heads: number;
  n_kv_heads: number;
  head_dim: number | null;
  bias: boolean;
  qk_norm: boolean;
  sliding_window: number | null;
  dropout: number;
}

export interface MlaMixer {
  type: "mla";
  n_heads: number;
  kv_lora_rank: number;
  q_lora_rank: number | null;
  qk_nope_head_dim: number;
  qk_rope_head_dim: number;
  v_head_dim: number;
  bias: boolean;
  dropout: number;
}

export interface SsmMixer {
  type: "ssm";
  expand: number;
  d_state: number;
  d_conv: number;
  dt_rank: number | null;
  bias: boolean;
}

export type MixerSpec = AttentionMixer | MlaMixer | SsmMixer;

export interface DenseFfn {
  type: "dense";
  activation: ActivationType;
  intermediate_size: number;
  bias: boolean;
}

export interface MoEFfn {
  type: "moe";
  activation: ActivationType;
  intermediate_size: number;
  num_experts: number;
  top_k: number;
  num_shared_experts: number;
  shared_intermediate_size: number | null;
  router_aux_loss_coef: number;
  bias: boolean;
}

export type FfnSpec = DenseFfn | MoEFfn;

export interface BlockSpec {
  name: string;
  norm_position: "pre" | "post";
  norm: NormConfig;
  mixer: MixerSpec;
  ffn: FfnSpec;
}

export interface BlockStage {
  name: string;
  repeat: number;
  blocks: BlockSpec[];
}

export interface ArchitectureSpec {
  schema_version: string;
  name: string;
  description: string;
  vocab_size: number;
  max_seq_len: number;
  d_model: number;
  tie_word_embeddings: boolean;
  embed_scale?: number | null;
  emb_dropout: number;
  pos_encoding: PosEncodingConfig;
  final_norm: NormConfig;
  init: InitConfig;
  stages: BlockStage[];
}

export interface ParallelismConfig {
  dp: number;
  tp: number;
  zero_stage: 0 | 1 | 2 | 3;
}

export interface TrainingSimConfig {
  precision: "fp32" | "bf16" | "fp16";
  optimizer: "adamw" | "adamw_8bit" | "sgd";
  micro_batch_size: number;
  seq_len: number | null;
  grad_accum_steps: number;
  activation_checkpointing: "none" | "selective" | "full";
  flash_attention: boolean;
  parallelism: ParallelismConfig;
  total_tokens: number | null;
  mfu: number;
  hardware_ids: string[] | null;
}

export interface LintDiagnostic {
  severity: "error" | "warning" | "info";
  code: string;
  location: string;
  message: string;
  suggestion: string | null;
}

export interface ParameterBreakdown {
  token_embedding: number;
  pos_embedding: number;
  attention: number;
  mla: number;
  ssm: number;
  ffn_dense: number;
  ffn_moe_router: number;
  ffn_moe_routed_total: number;
  ffn_moe_routed_active: number;
  ffn_moe_shared: number;
  norms: number;
  lm_head: number;
  tied_embeddings: boolean;
  total_params: number;
  active_params: number;
  non_embedding_params: number;
  active_non_embedding_params: number;
}

export interface FlopsBreakdown {
  seq_len: number;
  linear_fwd_flops_per_token: number;
  attention_quad_fwd_flops_per_token: number;
  ssm_scan_fwd_flops_per_token: number;
  lm_head_fwd_flops_per_token: number;
  total_fwd_flops_per_token: number;
  total_train_flops_per_token: number;
  naive_6n_flops_per_token: number;
  exact_to_6n_ratio: number;
}

export interface MemoryBreakdown {
  weights_bytes: number;
  gradients_bytes: number;
  optimizer_bytes: number;
  activations_bytes: number;
  logits_buffer_bytes: number;
  runtime_overhead_bytes: number;
  total_training_bytes: number;
  kv_cache_bytes_per_token: number;
  kv_cache_bytes_at_seq_len: number;
  ssm_state_bytes: number;
  inference_weights_bytes: number;
  total_inference_bytes_at_seq_len: number;
}

export interface ScalingEstimate {
  chinchilla_optimal_tokens: number;
  overtrained_100x_tokens: number;
  configured_tokens: number;
  tokens_per_active_param: number;
  total_training_flops: number;
}

export interface HardwareProfile {
  id: string;
  name: string;
  vendor: "apple" | "nvidia";
  memory_gb: number;
  usable_memory_gb: number;
  bf16_tflops: number;
  fp32_tflops: number;
  memory_bandwidth_gbps: number;
  hourly_cloud_usd: number | null;
}

export interface HardwareFit {
  profile: HardwareProfile;
  num_devices: number;
  fits_training: boolean;
  fits_inference: boolean;
  training_vram_pct: number;
  inference_vram_pct: number;
  estimated_tokens_per_sec: number;
  estimated_train_hours: number;
  estimated_cloud_cost_usd: number | null;
}

export interface ContextSweepPoint {
  seq_len: number;
  kv_cache_bytes: number;
  ssm_state_bytes: number;
  total_inference_bytes: number;
  total_training_bytes: number;
  attention_quad_share_pct: number;
  exact_to_6n_ratio: number;
}

export interface AnalysisReport {
  architecture_name: string;
  total_layers: number;
  sim_config: TrainingSimConfig;
  diagnostics: LintDiagnostic[];
  parameters: ParameterBreakdown;
  flops: FlopsBreakdown;
  memory: MemoryBreakdown;
  scaling: ScalingEstimate;
  hardware_fits: HardwareFit[];
  context_sweep: ContextSweepPoint[];
}

export interface PresetSummary {
  name: string;
  description: string;
  total_layers: number;
  d_model: number;
  vocab_size: number;
  max_seq_len: number;
  total_params: number;
  active_params: number;
  kv_cache_bytes_per_token: number;
}

export interface WorkspaceResponse {
  spec: ArchitectureSpec;
  arch_file: string | null;
}

export interface CodegenResponse {
  valid: boolean;
  diagnostics: LintDiagnostic[];
  config_json: string | null;
  model_py: string | null;
  verify_py: string | null;
}

export interface MetaVerifyResponse {
  available: boolean;
  verified: boolean;
  expected_params: number | null;
  actual_params: number | null;
  logits_shape: number[] | null;
  elapsed_ms: number | null;
  error: string | null;
}

export type SelectionTarget =
  | { kind: "global" }
  | { kind: "embedding" }
  | { kind: "stage"; stageIdx: number }
  | { kind: "block"; stageIdx: number; blockIdx: number }
  | { kind: "final_norm" }
  | { kind: "lm_head" };

// --- Milestone 3 Runtime Types ---

export interface TokenizerManifest {
  vocab_size: number;
  actual_vocab_size: number;
  special_tokens: string[];
  bos_token_id: number;
  eos_token_id: number;
  pad_token_id: number;
  tokenizer_path: string;
  sha256: string;
}

export interface TokenPiece {
  id: number;
  text: string;
  raw_token: string;
  byte_len: number;
}

export interface TokenizeInspection {
  text: string;
  token_count: number;
  char_count: number;
  byte_count: number;
  word_count: number;
  fertility: number;
  bytes_per_token: number;
  chars_per_token: number;
  pieces: TokenPiece[];
}

export interface TrainStepEvent {
  step: number;
  max_steps: number;
  train_loss: number;
  val_loss: number | null;
  lr: number;
  grad_norm: number;
  tokens_seen: number;
  tokens_per_sec: number;
  elapsed_sec: number;
  sample_text: string | null;
}

export interface ExportArtifact {
  format: "safetensors" | "gguf_f32" | "gguf_f16" | "gguf_q8_0";
  output_path: string;
  size_bytes: number;
  sha256: string;
  tensor_count: number;
}

export interface TrainJobStatus {
  state: "idle" | "running" | "completed" | "stopped" | "error";
  run_id: string | null;
  run_name: string | null;
  architecture_name: string | null;
  smoke_scaled: boolean;
  device: string | null;
  precision: string | null;
  total_params: number | null;
  step: number;
  max_steps: number;
  metrics: TrainStepEvent[];
  checkpoint_dir: string | null;
  exports: ExportArtifact[];
  error: string | null;
}

export interface CheckpointInfo {
  id: string;
  path: string;
  architecture_name: string;
  step: number;
  tokens_seen: number;
  last_loss: number;
}

export interface TokenCandidate {
  token_id: number;
  text: string;
  prob: number;
  logprob: number;
}

export interface GeneratedTokenStats {
  token_id: number;
  text: string;
  prob: number;
  logprob: number;
  entropy: number;
  top_candidates: TokenCandidate[];
}

export interface GenerationResult {
  prompt: string;
  generated_text: string;
  full_text: string;
  tokens: GeneratedTokenStats[];
  device: string;
  tokens_per_sec: number;
}

// --- Milestone 4 Curator, Post-Training & Eval Types ---

export interface CuratorConfig {
  min_chars: number;
  max_chars: number;
  min_alpha_ratio: number;
  max_dup_line_ratio: number;
  mask_pii: boolean;
  exact_dedup: boolean;
  near_dedup: boolean;
  minhash_threshold: number;
}

export interface CuratorReport {
  input_docs: number;
  kept_docs: number;
  dropped_length: number;
  dropped_quality: number;
  dropped_exact_dup: number;
  dropped_near_dup: number;
  pii_redactions: number;
  output_path: string | null;
  output_format: "jsonl" | "parquet" | "memory";
}

export interface CurateResponse {
  report: CuratorReport;
  documents: string[];
}

export interface LoraSummary {
  total_params: number;
  trainable_params: number;
  trainable_pct: number;
  adapted_modules: number;
  rank: number;
  alpha: number;
}

export interface PostTrainStepMetric {
  step: number;
  loss: number;
  aux_metric: number;
  kl_div: number | null;
}

export interface PostTrainResult {
  method: "sft" | "dpo" | "grpo";
  checkpoint_dir: string;
  adapter_dir: string | null;
  device: string;
  steps_completed: number;
  initial_loss: number;
  final_loss: number;
  final_aux_metric: number;
  lora: LoraSummary | null;
  elapsed_sec: number;
  metrics: PostTrainStepMetric[];
}

export interface PretrainedImportResult {
  model_type: string;
  architecture_name: string;
  checkpoint_dir: string;
  total_params: number;
  mapped_tensors: number;
  skipped_tensors: string[];
  warnings?: string[];
}

export interface McqItemResult {
  id: string;
  predicted_idx: number;
  answer_idx: number;
  correct: boolean;
  choice_scores: number[];
}

export interface EvalReport {
  checkpoint_dir: string;
  architecture_name: string;
  device: string;
  eval_tokens: number;
  eval_bytes: number;
  cross_entropy_loss: number;
  perplexity: number;
  bits_per_byte: number;
  mcq_accuracy: number;
  mcq_correct: number;
  mcq_total: number;
  mcq_results: McqItemResult[];
  elapsed_sec: number;
}

export interface RegressionComparison {
  base_checkpoint: string;
  candidate_checkpoint: string;
  base_perplexity: number;
  candidate_perplexity: number;
  perplexity_delta: number;
  base_bpb: number;
  candidate_bpb: number;
  bpb_delta: number;
  base_mcq_accuracy: number;
  candidate_mcq_accuracy: number;
  mcq_accuracy_delta: number;
  improved_perplexity: boolean;
  regressed: boolean;
}

// --- Automated Data Collector Types ---

export type CollectSource = "hf_dataset" | "wikipedia" | "arxiv" | "git_repo" | "urls";

export interface HfDatasetPreset {
  id: string;
  label: string;
  repo_id: string;
  config: string;
  split: string;
  text_column: string;
  language: string;
  description: string;
}

export interface CollectResult {
  dataset_name: string;
  source: string;
  raw_docs: number;
  kept_docs: number;
  skipped_items: number;
  total_chars: number;
  dataset_path: string | null;
  curator_report: CuratorReport | null;
  preview_docs: string[];
  elapsed_sec: number;
}

export interface CollectedDatasetInfo {
  name: string;
  source: string;
  path: string;
  num_docs: number;
  total_chars: number;
}
