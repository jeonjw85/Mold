import {
  Activity,
  AlertTriangle,
  Boxes,
  CheckCircle2,
  Code2,
  Cpu,
  Download,
  FileJson,
  Layers,
  Loader2,
  Save,
  Scissors,
  Terminal,
  XCircle,
} from "lucide-react";
import type { AnalysisReport, MetaVerifyResponse, PresetSummary } from "../types";

export type CenterTab = "composer" | "code" | "json" | "tokenizer" | "train" | "playground";

interface TopBarProps {
  modelName: string;
  onModelNameChange: (name: string) => void;
  presets: PresetSummary[];
  onLoadPreset: (presetName: string) => void;
  activeTab: CenterTab;
  onTabChange: (tab: CenterTab) => void;
  report: AnalysisReport | null;
  analyzing: boolean;
  archFile: string | null;
  dirty: boolean;
  saving: boolean;
  onSave: () => void;
  onDownloadModel: () => void;
  torchAvailable: boolean;
  verifyingMeta: boolean;
  metaResult: MetaVerifyResponse | null;
  onVerifyMeta: () => void;
}

export function TopBar({
  modelName,
  onModelNameChange,
  presets,
  onLoadPreset,
  activeTab,
  onTabChange,
  report,
  analyzing,
  archFile,
  dirty,
  saving,
  onSave,
  onDownloadModel,
  torchAvailable,
  verifyingMeta,
  metaResult,
  onVerifyMeta,
}: TopBarProps) {
  const errorCount = report ? report.diagnostics.filter((d) => d.severity === "error").length : 0;
  const warnCount = report ? report.diagnostics.filter((d) => d.severity === "warning").length : 0;
  const isValid = errorCount === 0;

  return (
    <header className="flex h-12 shrink-0 items-center justify-between gap-2 overflow-hidden border-b border-slate-800/90 bg-[#0e121a] px-3">
      {/* Left: Brand + Model Name + Preset */}
      <div className="flex min-w-0 items-center gap-2.5">
        <div className="flex items-center gap-2">
          <div className="flex h-7 w-7 items-center justify-center rounded-md bg-gradient-to-br from-cyan-500 to-violet-500 text-slate-950 shadow-sm shadow-cyan-500/20">
            <Boxes className="h-4 w-4 stroke-[2.2]" />
          </div>
          <span className="text-sm font-semibold tracking-tight text-slate-100">Mold</span>
          <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
            Studio
          </span>
        </div>

        <div className="h-4 w-px bg-slate-800" />

        <input
          type="text"
          value={modelName}
          onChange={(e) => onModelNameChange(e.target.value)}
          aria-label="Architecture Name"
          className="w-40 rounded border border-transparent bg-slate-900/70 px-2 py-1 font-mono text-xs font-medium text-slate-100 outline-none transition hover:border-slate-700 focus:border-cyan-500/70 focus:bg-slate-900"
        />

        <select
          aria-label="Load Built-in Preset"
          defaultValue=""
          onChange={(e) => {
            if (e.target.value) {
              onLoadPreset(e.target.value);
              e.target.value = "";
            }
          }}
          className="rounded border border-slate-800 bg-slate-900 px-2 py-1 text-xs text-slate-300 outline-none transition hover:border-slate-700 focus:border-cyan-500"
        >
          <option value="" disabled>
            Load Preset…
          </option>
          {presets.map((p) => (
            <option key={p.name} value={p.name}>
              {p.name} ({p.total_layers}L)
            </option>
          ))}
        </select>

        {/* Live status badge */}
        <div className="flex items-center gap-1.5">
          {analyzing ? (
            <span className="flex items-center gap-1 rounded-full bg-slate-800/80 px-2 py-0.5 text-[11px] text-slate-300">
              <Loader2 className="h-3 w-3 animate-spin text-cyan-400" />
              Analyzing
            </span>
          ) : isValid ? (
            <span className="flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-300">
              <CheckCircle2 className="h-3 w-3" />
              VALID
            </span>
          ) : (
            <span className="flex items-center gap-1 rounded-full border border-rose-500/40 bg-rose-500/15 px-2 py-0.5 text-[11px] font-medium text-rose-300">
              <XCircle className="h-3 w-3" />
              {errorCount} Error{errorCount > 1 ? "s" : ""}
            </span>
          )}
          {warnCount > 0 && (
            <span className="flex items-center gap-1 rounded-full border border-amber-500/30 bg-amber-500/10 px-2 py-0.5 text-[11px] text-amber-300">
              <AlertTriangle className="h-3 w-3" />
              {warnCount}
            </span>
          )}
        </div>
      </div>

      {/* Center: Mode Switcher */}
      <nav className="flex shrink-0 items-center rounded-lg border border-slate-800 bg-slate-950/70 p-0.5">
        {(
          [
            { id: "composer", label: "Composer", icon: Layers },
            { id: "code", label: "PyTorch", icon: Code2 },
            { id: "json", label: "JSON", icon: FileJson },
            { id: "tokenizer", label: "Tokenizer", icon: Scissors },
            { id: "train", label: "Train", icon: Activity },
            { id: "playground", label: "Playground", icon: Terminal },
          ] as const
        ).map(({ id, label, icon: Icon }) => {
          const active = activeTab === id;
          return (
            <button
              key={id}
              type="button"
              onClick={() => onTabChange(id)}
              className={`flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition ${
                active
                  ? "bg-slate-800 text-cyan-300 shadow-sm"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {label}
            </button>
          );
        })}
      </nav>

      {/* Right: Actions */}
      <div className="flex shrink-0 items-center gap-1.5">
        {torchAvailable && (
          <button
            type="button"
            disabled={!isValid || verifyingMeta}
            onClick={onVerifyMeta}
            title="Instantiate generated PyTorch model on torch.device('meta') with 0 bytes RAM"
            className={`flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition disabled:opacity-40 ${
              metaResult?.verified
                ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300 hover:bg-emerald-500/20"
                : "border-violet-500/40 bg-violet-500/15 text-violet-200 hover:bg-violet-500/25"
            }`}
          >
            {verifyingMeta ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Cpu className="h-3.5 w-3.5" />
            )}
            {metaResult?.verified ? `Meta OK (${metaResult.elapsed_ms}ms)` : "Verify Meta"}
          </button>
        )}

        {archFile && (
          <button
            type="button"
            disabled={!dirty || saving}
            onClick={onSave}
            title={`Save to ${archFile}`}
            className="flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs font-medium text-slate-200 transition hover:border-cyan-500/60 disabled:opacity-40"
          >
            <Save className="h-3.5 w-3.5" />
            {saving ? "Saving…" : dirty ? "Save*" : "Saved"}
          </button>
        )}

        <button
          type="button"
          disabled={!isValid}
          onClick={onDownloadModel}
          className="flex items-center gap-1.5 rounded-md bg-cyan-500 px-2.5 py-1 text-xs font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:opacity-40"
        >
          <Download className="h-3.5 w-3.5" />
          Export model.py
        </button>
      </div>
    </header>
  );
}
