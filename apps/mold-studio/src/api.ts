import type {
  AnalysisReport,
  ArchitectureSpec,
  CodegenResponse,
  MetaVerifyResponse,
  PresetSummary,
  TrainingSimConfig,
  WorkspaceResponse,
} from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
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
};
