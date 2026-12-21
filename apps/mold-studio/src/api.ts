import type {
  AnalysisReport,
  ArchitectureSpec,
  CheckpointInfo,
  CodegenResponse,
  CollectResult,
  CollectSource,
  CollectedDatasetInfo,
  CurateResponse,
  CuratorConfig,
  EvalReport,
  ExportArtifact,
  GenerationResult,
  HfDatasetPreset,
  MetaVerifyResponse,
  PostTrainResult,
  PresetSummary,
  PretrainedImportResult,
  RegressionComparison,
  TokenizeInspection,
  TokenizerManifest,
  TrainJobStatus,
  TrainingSimConfig,
  WorkspaceResponse,
} from "./types";

const API_BASE =
  typeof window !== "undefined" &&
  (window.location.protocol === "tauri:" ||
    window.location.hostname === "tauri.localhost")
    ? "http://127.0.0.1:8420"
    : "";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () =>
    requestJson<{
      status: string;
      version: string;
      arch_file: string | null;
      torch_available: boolean;
      mlx_available: boolean;
    }>("/api/health"),

  listPresets: () => requestJson<PresetSummary[]>("/api/presets"),

  getPreset: (name: string) =>
    requestJson<ArchitectureSpec>(`/api/presets/${encodeURIComponent(name)}`),

  getWorkspace: () => requestJson<WorkspaceResponse>("/api/workspace"),

  saveWorkspace: (spec: ArchitectureSpec) =>
    requestJson<{ saved: boolean; arch_file: string }>("/api/workspace/save", {
      method: "POST",
      body: JSON.stringify({ spec }),
    }),

  analyze: (spec: ArchitectureSpec, sim: TrainingSimConfig) =>
    requestJson<AnalysisReport>("/api/analyze", {
      method: "POST",
      body: JSON.stringify({ spec, sim }),
    }),

  codegen: (spec: ArchitectureSpec) =>
    requestJson<CodegenResponse>("/api/codegen", {
      method: "POST",
      body: JSON.stringify({ spec }),
    }),

  verifyMeta: (spec: ArchitectureSpec) =>
    requestJson<MetaVerifyResponse>("/api/verify/meta", {
      method: "POST",
      body: JSON.stringify({ spec }),
    }),

  tokenizerStatus: () =>
    requestJson<{ trained: boolean; manifest: TokenizerManifest | null }>(
      "/api/tokenizer/status",
    ),

  tokenizerTrain: (payload: {
    vocab_size: number;
    corpus_text?: string | null;
    dataset_path?: string | null;
    use_sample_corpus: boolean;
  }) =>
    requestJson<{ manifest: TokenizerManifest; samples: TokenizeInspection[] }>(
      "/api/tokenizer/train",
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
    ),

  tokenizerInspect: (text: string) =>
    requestJson<TokenizeInspection>("/api/tokenizer/inspect", {
      method: "POST",
      body: JSON.stringify({ text }),
    }),

  trainStart: (payload: {
    spec: ArchitectureSpec;
    run_name: string;
    max_steps: number;
    seq_len: number;
    micro_batch_size: number;
    lr: number;
    lr_schedule: "wsd" | "cosine" | "constant";
    backend: "pytorch_local" | "mlx_local";
    device: "auto" | "cuda" | "mps" | "cpu";
    precision: "auto" | "bf16" | "fp16" | "fp32";
    vocab_size: number;
    corpus_text?: string | null;
    dataset_path?: string | null;
    use_sample_corpus: boolean;
    smoke_scale: boolean;
    export_gguf: boolean;
  }) =>
    requestJson<TrainJobStatus>("/api/train/start", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  trainStatus: () => requestJson<TrainJobStatus>("/api/train/status"),

  trainStop: () =>
    requestJson<TrainJobStatus>("/api/train/stop", {
      method: "POST",
    }),

  listCheckpoints: () => requestJson<CheckpointInfo[]>("/api/checkpoints"),

  playgroundGenerate: (payload: {
    checkpoint_dir: string;
    prompt: string;
    max_new_tokens: number;
    temperature: number;
    top_k: number;
  }) =>
    requestJson<GenerationResult>("/api/playground/generate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  exportCheckpoint: (payload: {
    checkpoint_dir: string;
    format: "safetensors" | "gguf_f16" | "gguf_f32";
  }) =>
    requestJson<ExportArtifact>("/api/export", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  curate: (payload: { documents: string[]; config: Partial<CuratorConfig> }) =>
    requestJson<CurateResponse>("/api/curate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  importHf: (payload: { source: string; name?: string | null }) =>
    requestJson<PretrainedImportResult>("/api/import-hf", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  posttrainRun: (payload: {
    checkpoint_dir: string;
    method: "sft" | "dpo" | "grpo";
    max_steps: number;
    lr: number;
    lora_rank: number;
    lora_alpha: number;
    beta: number;
    group_size: number;
    device: "auto" | "cuda" | "mps" | "cpu";
  }) =>
    requestJson<PostTrainResult>("/api/posttrain/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  evalRun: (payload: {
    checkpoint_dir: string;
    device: "auto" | "cuda" | "mps" | "cpu";
  }) =>
    requestJson<EvalReport>("/api/eval/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  evalCompare: (payload: {
    base_checkpoint: string;
    candidate_checkpoint: string;
    device: "auto" | "cuda" | "mps" | "cpu";
  }) =>
    requestJson<RegressionComparison>("/api/eval/compare", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  collectPresets: () => requestJson<HfDatasetPreset[]>("/api/collect/presets"),

  collectRun: (payload: {
    source: CollectSource;
    name: string;
    hf_preset?: string | null;
    hf_repo_id?: string | null;
    hf_config?: string;
    wiki_lang?: string;
    wiki_query?: string | null;
    arxiv_query?: string;
    git_target?: string | null;
    urls?: string[];
    respect_robots?: boolean;
    max_docs: number;
    run_curator: boolean;
  }) =>
    requestJson<CollectResult>("/api/collect/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  listDatasets: () => requestJson<CollectedDatasetInfo[]>("/api/datasets"),
};
