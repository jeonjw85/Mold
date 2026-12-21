import { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Download,
  Languages,
  Loader2,
  Save,
  XCircle,
} from "lucide-react";
import { useI18n } from "../i18n";
import { Toast } from "./Toast";
import type { AnalysisReport, MetaVerifyResponse, PresetSummary } from "../types";
import type { WorkspaceTab } from "./ActivityRail";
import { MoldLogo } from "./MoldLogo";

interface TopBarProps {
  modelName: string;
  onModelNameChange: (name: string) => void;
  presets: PresetSummary[];
  onLoadPreset: (presetName: string) => void;
  activeTab: WorkspaceTab;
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

const TAB_TITLES: Record<WorkspaceTab, string> = {
  composer: "Architecture Composer",
  code: "Standalone PyTorch Codegen",
  json: "arch.json IR Spec",
  curator: "Data Foundry & Curator",
  tokenizer: "Byte-Level BPE Tokenizer Lab",
  train: "From-Scratch Pretrain Workbench",
  posttrain: "Post-Training (LoRA · SFT · DPO · GRPO) & HF Import",
  eval: "Automated Evaluation & Regression Suite",
  playground: "Interactive Logprob & Entropy Playground",
};

export function TopBar({
  modelName,
  onModelNameChange,
  presets,
  onLoadPreset,
  activeTab,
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
  const { language, toggleLanguage, t } = useI18n();
  const [nameDraft, setNameDraft] = useState(modelName);
  const [downloadNotice, setDownloadNotice] = useState<string | null>(null);
  useEffect(() => {
    setNameDraft(modelName);
  }, [modelName]);
  useEffect(() => {
    if (!downloadNotice) return;
    const timer = window.setTimeout(() => setDownloadNotice(null), 4000);
    return () => window.clearTimeout(timer);
  }, [downloadNotice]);

  const errorCount = report ? report.diagnostics.filter((d) => d.severity === "error").length : 0;
  const warnCount = report ? report.diagnostics.filter((d) => d.severity === "warning").length : 0;
  const isValid = errorCount === 0;

  return (
    <>
      <header className="flex h-12 shrink-0 items-center justify-between gap-2 overflow-hidden border-b border-zinc-800/90 bg-[#131612] px-3">
      {/* Left: Brand + Model Name + Preset */}
      <div className="flex min-w-0 items-center gap-2.5">
        <div className="flex shrink-0 items-center gap-2">
          <MoldLogo className="h-7 w-7" />
          <span className="text-sm font-semibold tracking-tight text-zinc-100">Mold</span>
          <span className="rounded border border-zinc-800 bg-zinc-900 px-1.5 py-0.5 font-mono text-[13px] text-zinc-400">
            Studio
          </span>
        </div>

        <div className="h-4 w-px bg-zinc-800" />

        <input
          type="text"
          value={nameDraft}
          onChange={(e) => {
            const v = e.target.value;
            setNameDraft(v);
            if (v.trim().length > 0) onModelNameChange(v.trim());
          }}
          onBlur={() => {
            if (!nameDraft.trim()) setNameDraft(modelName);
          }}
          aria-label="Architecture Name"
          className="w-40 rounded border border-transparent bg-zinc-900/70 px-2 py-1 font-mono text-xs font-medium text-zinc-100 outline-none transition hover:border-zinc-700 focus:border-[#4f8fbf]/70 focus:bg-zinc-900"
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
          className="rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-xs text-zinc-300 outline-none transition hover:border-zinc-700 focus:border-[#4f8fbf]"
        >
          <option value="" disabled>
            {t("Load Preset…")}
          </option>
          {presets.map((p) => (
            <option key={p.name} value={p.name}>
              {p.name} ({p.total_layers}L)
            </option>
          ))}
        </select>

        <div className="flex items-center gap-1.5">
          {analyzing ? (
            <span className="flex items-center gap-1 rounded-full bg-zinc-800/80 px-2 py-0.5 text-[14px] text-zinc-300">
              <Loader2 className="h-3 w-3 animate-spin text-[#6fa8d1]" />
              {t("Analyzing")}
            </span>
          ) : isValid ? (
            <span className="flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[14px] font-medium text-emerald-300">
              <CheckCircle2 className="h-3 w-3" />
              {t("VALID")}
            </span>
          ) : (
            <span className="flex items-center gap-1 rounded-full border border-rose-500/40 bg-rose-500/15 px-2 py-0.5 text-[14px] font-medium text-rose-300">
              <XCircle className="h-3 w-3" />
              {language === "ko"
                ? `오류 ${errorCount}개`
                : `${errorCount} Error${errorCount > 1 ? "s" : ""}`}
            </span>
          )}
          {warnCount > 0 && (
            <span className="flex items-center gap-1 rounded-full border border-amber-500/30 bg-amber-500/10 px-2 py-0.5 text-[14px] text-amber-300">
              <AlertTriangle className="h-3 w-3" />
              {warnCount}
            </span>
          )}
        </div>
      </div>

      {/* Center: Active Workspace Breadcrumb */}
      <div className="hidden truncate font-mono text-xs text-zinc-400 lg:block">
        {t(TAB_TITLES[activeTab])}
      </div>

      {/* Right: Actions */}
      <div className="flex shrink-0 items-center gap-1.5">
        <button
          type="button"
          onClick={toggleLanguage}
          title={language === "ko" ? "Switch to English" : "한국어로 전환"}
          className="flex items-center gap-1.5 rounded-md border border-zinc-800 bg-zinc-900 px-2.5 py-1 text-xs font-medium text-zinc-300 transition hover:border-zinc-700 hover:text-zinc-100"
        >
          <Languages className="h-3.5 w-3.5" />
          {language === "ko" ? "한국어" : "English"}
        </button>
        {torchAvailable && (
          <button
            type="button"
            disabled={!isValid || verifyingMeta}
            onClick={onVerifyMeta}
            title={t("Instantiate generated PyTorch model on torch.device('meta') with 0 bytes RAM")}
            className={`flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition disabled:opacity-40 ${
              metaResult?.verified
                ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300 hover:bg-emerald-500/20"
                : "border-[#7d9180]/40 bg-[#7d9180]/15 text-[#c9d6c9] hover:bg-[#7d9180]/25"
            }`}
          >
            {verifyingMeta ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Cpu className="h-3.5 w-3.5" />
            )}
            {metaResult?.verified ? `Meta OK (${metaResult.elapsed_ms}ms)` : t("Verify Meta")}
          </button>
        )}

        {archFile && (
          <button
            type="button"
            disabled={!dirty || saving}
            onClick={onSave}
            title={`Save to ${archFile}`}
            className="flex items-center gap-1.5 rounded-md border border-zinc-700 bg-zinc-800 px-2.5 py-1 text-xs font-medium text-zinc-200 transition hover:border-[#4f8fbf]/60 disabled:opacity-40"
          >
            <Save className="h-3.5 w-3.5" />
            {saving ? t("Saving…") : dirty ? t("Save*") : t("Saved")}
          </button>
        )}

        <button
          type="button"
          disabled={!isValid}
          onClick={() => {
            onDownloadModel();
            setDownloadNotice(`${modelName}_model.py`);
          }}
          className="flex items-center gap-1.5 rounded-md bg-[#4f8fbf] px-2.5 py-1 text-xs font-semibold text-zinc-950 transition hover:bg-[#6fa8d1] disabled:opacity-40"
        >
          <Download className="h-3.5 w-3.5" />
          {t("Export model.py")}
        </button>
      </div>
      </header>
      {downloadNotice && (
        <Toast
          title={t("Download started")}
          detail={`${downloadNotice} · ${t("Check your Downloads folder.")}`}
        />
      )}
    </>
  );
}
