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

function extractErrorMessage(status: number, bodyText: string): string {
  const trimmed = bodyText.trim();
  if (!trimmed) {
    return `HTTP ${status} error`;
  }
  try {
    const parsed = JSON.parse(trimmed) as { detail?: unknown };
    if (typeof parsed.detail === "string" && parsed.detail.trim()) {
      return parsed.detail.trim();
    }
    if (Array.isArray(parsed.detail)) {
      const items = parsed.detail
        .map((entry) => {
          if (entry && typeof entry === "object") {
            const loc = Array.isArray((entry as { loc?: unknown }).loc)
              ? ((entry as { loc: unknown[] }).loc as unknown[]).join(".")
              : "";
            const msg = String((entry as { msg?: unknown }).msg ?? "");
            return loc ? `${loc}: ${msg}` : msg;
          }
          return String(entry);
        })
        .filter(Boolean);
      if (items.length > 0) {
        return items.join("; ");
      }
    }
  } catch {
    // Non-JSON error body
  }
  return `HTTP ${status}: ${trimmed.slice(0, 300)}`;
}

async function requestJson<T>(
  url: string,
  init?: RequestInit,
  timeoutMs = 30_000,
): Promise<T> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${API_BASE}${url}`, {
      headers: { "Content-Type": "application/json" },
      ...init,
      signal: controller.signal,
    });
    if (!res.ok) {
      const text = await res.text();
      throw new Error(extractErrorMessage(res.status, text));
    }
    return (await res.json()) as T;
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new Error(`Request timed out after ${Math.round(timeoutMs / 1000)}s (${url})`);
    }
    if (err instanceof TypeError) {
      throw new Error("Cannot connect to Mold Server. Ensure `mold studio` is running.");
    }
    throw err;
  } finally {
    window.clearTimeout(timer);
  }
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

  validateSpec: (raw: unknown) =>
    requestJson<ArchitectureSpec>("/api/spec/validate", {
      method: "POST",
      body: JSON.stringify(raw),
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
      180_000,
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
    requestJson<GenerationResult>(
      "/api/playground/generate",
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
      180_000,
    ),

  exportCheckpoint: (payload: {
    checkpoint_dir: string;
    format: "safetensors" | "gguf_f16" | "gguf_f32" | "gguf_q8_0";
  }) =>
    requestJson<ExportArtifact>(
      "/api/export",
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
      300_000,
    ),

  curate: (payload: { documents: string[]; config: Partial<CuratorConfig> }) =>
    requestJson<CurateResponse>(
      "/api/curate",
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
      120_000,
    ),

  importHf: (payload: { source: string; name?: string | null }) =>
    requestJson<PretrainedImportResult>(
      "/api/import-hf",
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
      600_000,
    ),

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
    requestJson<PostTrainResult>(
      "/api/posttrain/run",
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
      600_000,
    ),

  evalRun: (payload: {
    checkpoint_dir: string;
    device: "auto" | "cuda" | "mps" | "cpu";
  }) =>
    requestJson<EvalReport>(
      "/api/eval/run",
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
      300_000,
    ),

  evalCompare: (payload: {
    base_checkpoint: string;
    candidate_checkpoint: string;
    device: "auto" | "cuda" | "mps" | "cpu";
  }) =>
    requestJson<RegressionComparison>(
      "/api/eval/compare",
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
      300_000,
    ),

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
    max_mb: number;
    run_curator: boolean;
  }) =>
    requestJson<CollectResult>(
      "/api/collect/run",
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
      300_000,
    ),

  listDatasets: () => requestJson<CollectedDatasetInfo[]>("/api/datasets"),
};
