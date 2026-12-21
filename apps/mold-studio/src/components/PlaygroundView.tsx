import { useCallback, useEffect, useState } from "react";
import { Loader2, Package, RefreshCw, Send, Terminal } from "lucide-react";
import { api } from "../api";
import { useI18n } from "../i18n";
import { fmtBytes } from "../format";
import type {
  CheckpointInfo,
  ExportArtifact,
  GeneratedTokenStats,
  GenerationResult,
} from "../types";

interface PlaygroundViewProps {
  initialCheckpointDir: string | null;
}

function tokenHeatmapClass(entropy: number, selected: boolean): string {
  const ring = selected ? "ring-2 ring-white" : "";
  if (entropy < 1.2) {
    return `border-emerald-500/45 bg-emerald-500/20 text-emerald-100 ${ring}`;
  }
  if (entropy < 2.8) {
    return `border-amber-500/45 bg-amber-500/20 text-amber-100 ${ring}`;
  }
  return `border-rose-500/45 bg-rose-500/20 text-rose-100 ${ring}`;
}

export function PlaygroundView({ initialCheckpointDir }: PlaygroundViewProps) {
  const { t } = useI18n();
  const [checkpoints, setCheckpoints] = useState<CheckpointInfo[]>([]);
  const [selectedCkpt, setSelectedCkpt] = useState<string>(initialCheckpointDir ?? "");
  const [prompt, setPrompt] = useState("Transformers ");
  const [maxTokens, setMaxTokens] = useState(32);
  const [temperature, setTemperature] = useState(0.7);
  const [topK, setTopK] = useState(20);

  const [generating, setGenerating] = useState(false);
  const [result, setResult] = useState<GenerationResult | null>(null);
  const [selectedTokIdx, setSelectedTokIdx] = useState<number>(0);
  const [exporting, setExporting] = useState(false);
  const [lastExport, setLastExport] = useState<ExportArtifact | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refreshCheckpoints = useCallback(async () => {
    try {
      const list = await api.listCheckpoints();
      setCheckpoints(list);
      setSelectedCkpt((prev) => prev || (list[0]?.path ?? ""));
    } catch {
      // Ignore transient errors
    }
  }, []);

  useEffect(() => {
    refreshCheckpoints();
  }, [refreshCheckpoints]);

  useEffect(() => {
    if (initialCheckpointDir) {
      setSelectedCkpt(initialCheckpointDir);
    }
  }, [initialCheckpointDir]);

  const handleGenerate = async () => {
    if (!selectedCkpt) return;
    setGenerating(true);
    setError(null);
    try {
      const res = await api.playgroundGenerate({
        checkpoint_dir: selectedCkpt,
        prompt,
        max_new_tokens: maxTokens,
        temperature,
        top_k: topK,
      });
      setResult(res);
      setSelectedTokIdx(0);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setGenerating(false);
    }
  };

  const handleExport = async (format: "safetensors" | "gguf_f16" | "gguf_q8_0") => {
    if (!selectedCkpt) return;
    setExporting(true);
    setError(null);
    try {
      const art = await api.exportCheckpoint({ checkpoint_dir: selectedCkpt, format });
      setLastExport(art);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setExporting(false);
    }
  };

  const activeToken: GeneratedTokenStats | null =
    result && result.tokens[selectedTokIdx] ? result.tokens[selectedTokIdx] : null;

  return (
    <div className="flex h-full min-h-0 flex-1 overflow-hidden bg-[#10120f]">
      {/* Left: Checkpoint & Sampling Controls */}
      <aside className="flex w-84 shrink-0 flex-col border-r border-zinc-800 bg-[#151814]">
        <div className="flex items-center justify-between border-b border-zinc-800 px-4 py-3">
          <span className="flex items-center gap-2 text-xs font-semibold text-zinc-200">
            <Terminal className="h-4 w-4 text-[#d2a148]" />
            {t("Checkpoint & Decoding")}
          </span>
          <button
            type="button"
            onClick={refreshCheckpoints}
            title={t("Refresh checkpoints")}
            className="rounded p-1 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </button>
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto p-4">
          <label className="block">
            <span className="mb-1 block text-[14px] text-zinc-400">{t("Trained Checkpoint")}</span>
            <select
              value={selectedCkpt}
              onChange={(e) => setSelectedCkpt(e.target.value)}
              className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-2 py-1.5 font-mono text-xs text-zinc-100"
            >
              {checkpoints.length === 0 ? (
                <option value="">{t("No checkpoints yet. Run Train first.")}</option>
              ) : (
                checkpoints.map((c) => (
                  <option key={c.path} value={c.path}>
                    {c.id} (step {c.step}, loss {c.last_loss.toFixed(2)})
                  </option>
                ))
              )}
            </select>
          </label>

          <label className="block">
            <div className="mb-1 flex justify-between text-[14px] text-zinc-400">
              <span>{t("Temperature")}</span>
              <span className="font-mono text-zinc-200">{temperature.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0}
              max={1.5}
              step={0.05}
              value={temperature}
              onChange={(e) => setTemperature(Number(e.target.value))}
              className="w-full accent-[#d2a148]"
            />
          </label>

          <div className="grid grid-cols-2 gap-2">
            <label className="block">
              <span className="mb-1 block text-[14px] text-zinc-400">{t("Max New Tokens")}</span>
              <input
                type="number"
                min={1}
                max={256}
                value={maxTokens}
                onChange={(e) => setMaxTokens(Math.max(1, Number(e.target.value) || 32))}
                className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-2 py-1.5 font-mono text-xs text-zinc-100"
              />
            </label>
            <label className="block">
              <span className="mb-1 block text-[14px] text-zinc-400">Top-K</span>
              <input
                type="number"
                min={0}
                max={200}
                value={topK}
                onChange={(e) => setTopK(Math.max(0, Number(e.target.value) || 20))}
                className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-2 py-1.5 font-mono text-xs text-zinc-100"
              />
            </label>
          </div>

          <div className="space-y-2 border-t border-zinc-800 pt-3">
            <div className="flex items-center gap-1.5 text-[14px] font-semibold text-zinc-400">
              <Package className="h-3.5 w-3.5 text-[#9aae9c]" />
              {t("Export Checkpoint")}
            </div>
            <div className="grid grid-cols-3 gap-1.5">
              <button
                type="button"
                disabled={!selectedCkpt || exporting}
                onClick={() => handleExport("safetensors")}
                className="rounded-md border border-zinc-700 bg-zinc-900 py-1.5 font-mono text-[13px] text-zinc-200 hover:border-[#bd8f3a]/60 disabled:opacity-40"
              >
                Safetensors
              </button>
              <button
                type="button"
                disabled={!selectedCkpt || exporting}
                onClick={() => handleExport("gguf_f16")}
                className="rounded-md border border-zinc-700 bg-zinc-900 py-1.5 font-mono text-[13px] text-zinc-200 hover:border-[#bd8f3a]/60 disabled:opacity-40"
              >
                GGUF F16
              </button>
              <button
                type="button"
                disabled={!selectedCkpt || exporting}
                onClick={() => handleExport("gguf_q8_0")}
                className="rounded-md border border-zinc-700 bg-zinc-900 py-1.5 font-mono text-[13px] text-zinc-200 hover:border-[#bd8f3a]/60 disabled:opacity-40"
              >
                GGUF Q8_0
              </button>
            </div>
            {lastExport && (
              <div className="rounded-md border border-emerald-500/30 bg-emerald-500/10 p-2 font-mono text-[13px] text-emerald-200">
                {t("Exported {format} ({size})", { format: lastExport.format, size: fmtBytes(lastExport.size_bytes) })}
                <div className="mt-0.5 truncate text-zinc-400">{lastExport.output_path}</div>
              </div>
            )}
          </div>
        </div>
      </aside>

      {/* Right: Prompt + Entropy Heatmap + Top-K Logprob Debugger */}
      <div className="flex min-w-0 flex-1 flex-col overflow-y-auto p-6">
        <div className="mx-auto w-full max-w-4xl space-y-5">
          <div>
            <h2 className="text-base font-semibold text-zinc-100">
              {t("Interactive Generation & Logprob Debugger")}
            </h2>
            <p className="mt-0.5 text-xs text-zinc-400">
              {t("Click any generated token to inspect its probability, logprob, Shannon entropy (bits), and competing Top-5 candidates.")}
            </p>
          </div>

          <div className="flex gap-2">
            <input
              type="text"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !generating) handleGenerate();
              }}
              placeholder={t("Enter prompt (e.g. Transformers , 생성형 언어 모델은)…")}
              className="flex-1 rounded-lg border border-zinc-800 bg-[#1a1d19] px-3.5 py-2 font-mono text-xs text-zinc-100 outline-none focus:border-[#bd8f3a]"
            />
            <button
              type="button"
              disabled={!selectedCkpt || generating}
              onClick={handleGenerate}
              className="flex items-center gap-1.5 rounded-lg bg-[#bd8f3a] px-4 py-2 text-xs font-semibold text-zinc-950 transition hover:bg-[#d2a148] disabled:opacity-40"
            >
              {generating ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Send className="h-3.5 w-3.5" />
              )}
              {t("Generate")}
            </button>
          </div>

          {error && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 font-mono text-xs text-rose-300">
              {error}
            </div>
          )}

          {/* Heatmap Token Output */}
          <div className="rounded-xl border border-zinc-800 bg-[#1a1d19] p-4">
            <div className="mb-3 flex items-center justify-between">
              <span className="text-xs font-semibold text-zinc-300">
                {t("Entropy-Colored Generation")}
              </span>
              <div className="flex items-center gap-3 font-mono text-[13px]">
                <span className="text-emerald-300">● {t("Low H (<1.2b)")}</span>
                <span className="text-amber-300">● {t("Mid H")}</span>
                <span className="text-rose-300">● {t("High H (>2.8b)")}</span>
                {result && (
                  <span className="text-zinc-400">
                    {result.tokens_per_sec} tok/s ({result.device})
                  </span>
                )}
              </div>
            </div>

            {result ? (
              <div className="flex flex-wrap items-center gap-1 font-mono text-xs leading-relaxed">
                <span className="rounded bg-zinc-800/80 px-1.5 py-0.5 text-zinc-400 whitespace-pre">
                  {result.prompt}
                </span>
                {result.tokens.map((tok, idx) => (
                  <button
                    key={`${tok.token_id}-${idx}`}
                    type="button"
                    onClick={() => setSelectedTokIdx(idx)}
                    className={`rounded border px-1.5 py-0.5 whitespace-pre transition ${tokenHeatmapClass(
                      tok.entropy,
                      idx === selectedTokIdx,
                    )}`}
                  >
                    {tok.text === "\n" ? "↵" : tok.text}
                  </button>
                ))}
              </div>
            ) : (
              <div className="text-xs text-zinc-500">
                {t("Select a trained checkpoint and click Generate to inspect token probabilities.")}
              </div>
            )}
          </div>

          {/* Token Logprob / Top-5 Candidate Inspector */}
          {activeToken && (
            <div className="rounded-xl border border-zinc-800 bg-[#1a1d19] p-4">
              <div className="mb-3 flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <span className="text-xs font-semibold text-zinc-300">
                    {t("Step #{step} Token Distribution", { step: selectedTokIdx + 1 })}
                  </span>
                  <span className="rounded bg-zinc-800 px-2 py-0.5 font-mono text-xs text-[#dfb86c]">
                    {JSON.stringify(activeToken.text)} (id={activeToken.token_id})
                  </span>
                </div>
                <div className="flex items-center gap-4 font-mono text-xs tabular-nums">
                  <span className="text-emerald-300">
                    p={(activeToken.prob * 100).toFixed(1)}%
                  </span>
                  <span className="text-zinc-300">logp={activeToken.logprob.toFixed(3)}</span>
                  <span className="text-[#b8c7b9]">H={activeToken.entropy.toFixed(2)} bits</span>
                </div>
              </div>

              <div className="space-y-2">
                {activeToken.top_candidates.map((cand) => {
                  const pct = Math.min(100, cand.prob * 100);
                  const isChosen = cand.token_id === activeToken.token_id;
                  return (
                    <div key={cand.token_id} className="flex items-center gap-3 font-mono text-xs">
                      <span
                        className={`w-28 truncate ${
                          isChosen ? "font-semibold text-[#dfb86c]" : "text-zinc-300"
                        }`}
                      >
                        {JSON.stringify(cand.text)}
                      </span>
                      <div className="h-2.5 flex-1 overflow-hidden rounded-full bg-zinc-900">
                        <div
                          style={{ width: `${pct}%` }}
                          className={`h-full ${isChosen ? "bg-[#d2a148]" : "bg-[#7d9180]/70"}`}
                        />
                      </div>
                      <span className="w-16 text-right text-zinc-200 tabular-nums">
                        {pct.toFixed(1)}%
                      </span>
                      <span className="w-16 text-right text-zinc-500 tabular-nums">
                        {cand.logprob.toFixed(2)}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
