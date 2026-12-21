import { useCallback, useEffect, useState } from "react";
import {
  ArrowRight,
  CheckCircle2,
  Download,
  Loader2,
  Play,
  RefreshCw,
  Sparkles,
} from "lucide-react";
import { api } from "../api";
import { useI18n } from "../i18n";
import type {
  CheckpointInfo,
  PostTrainResult,
  PostTrainStepMetric,
  PretrainedImportResult,
} from "../types";

interface PostTrainViewProps {
  onOpenPlayground: (checkpointDir: string) => void;
  onCompareInEval: (baseCkpt: string, candCkpt: string) => void;
}

function PostTrainCurve({
  metrics,
  method,
}: {
  metrics: PostTrainStepMetric[];
  method: "sft" | "dpo" | "grpo";
}) {
  const { t } = useI18n();
  if (metrics.length === 0) return null;
  const w = 520;
  const h = 160;
  const padL = 46;
  const padR = 14;
  const padT = 16;
  const padB = 22;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const vals = metrics.map((m) => m.loss);
  const minV = Math.min(...vals);
  const maxV = Math.max(...vals, minV + 0.05);
  const toX = (i: number) => padL + (i / Math.max(1, metrics.length - 1)) * plotW;
  const toY = (v: number) => padT + plotH - ((v - minV) / Math.max(1e-6, maxV - minV)) * plotH;
  const path = metrics
    .map((m, i) => `${i === 0 ? "M" : "L"} ${toX(i).toFixed(1)} ${toY(m.loss).toFixed(1)}`)
    .join(" ");

  return (
    <div className="rounded-xl border border-zinc-800 bg-[#1a1d19] p-3.5">
      <div className="mb-2 flex items-center justify-between">
        <span className="text-xs font-semibold text-zinc-300">
          {t("{method} Loss Trajectory", { method: method.toUpperCase() })}
        </span>
        <span className="font-mono text-[13px] text-[#dfb86c]">
          {metrics[0].loss.toFixed(4)} → {metrics[metrics.length - 1].loss.toFixed(4)}
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="h-40 w-full">
        {[0, 0.5, 1].map((t) => {
          const y = padT + plotH * (1 - t);
          return (
            <g key={t}>
              <line x1={padL} y1={y} x2={w - padR} y2={y} stroke="#262b24" strokeDasharray="2 3" />
              <text
                x={padL - 6}
                y={y + 3}
                textAnchor="end"
                fill="#7f867b"
                fontSize="8.5"
                fontFamily="monospace"
              >
                {(minV + (maxV - minV) * t).toFixed(2)}
              </text>
            </g>
          );
        })}
        <path d={path} fill="none" stroke="#d2a148" strokeWidth="2" />
      </svg>
    </div>
  );
}

export function PostTrainView({ onOpenPlayground, onCompareInEval }: PostTrainViewProps) {
  const { t } = useI18n();
  const [checkpoints, setCheckpoints] = useState<CheckpointInfo[]>([]);
  const [selectedCkpt, setSelectedCkpt] = useState("");
  const [method, setMethod] = useState<"sft" | "dpo" | "grpo">("sft");
  const [steps, setSteps] = useState(12);
  const [lr, setLr] = useState(0.001);
  const [loraRank, setLoraRank] = useState(8);
  const [loraAlpha, setLoraAlpha] = useState(16);
  const [beta, setBeta] = useState(0.1);
  const [groupSize, setGroupSize] = useState(4);
  const [device, setDevice] = useState<"auto" | "cuda" | "mps" | "cpu">("auto");

  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<PostTrainResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [hfSource, setHfSource] = useState("");
  const [importing, setImporting] = useState(false);
  const [importRes, setImportRes] = useState<PretrainedImportResult | null>(null);

  const refreshCheckpoints = useCallback(async () => {
    try {
      const list = await api.listCheckpoints();
      setCheckpoints(list);
      setSelectedCkpt((prev) => prev || (list[0]?.path ?? ""));
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    refreshCheckpoints();
  }, [refreshCheckpoints]);

  const handleRun = async () => {
    if (!selectedCkpt) return;
    setRunning(true);
    setError(null);
    try {
      const res = await api.posttrainRun({
        checkpoint_dir: selectedCkpt,
        method,
        max_steps: steps,
        lr,
        lora_rank: loraRank,
        lora_alpha: loraAlpha,
        beta,
        group_size: groupSize,
        device,
      });
      setResult(res);
      await refreshCheckpoints();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  };

  const handleImportHf = async () => {
    if (!hfSource.trim()) return;
    setImporting(true);
    setError(null);
    try {
      const res = await api.importHf({ source: hfSource.trim() });
      setImportRes(res);
      setSelectedCkpt(res.checkpoint_dir);
      await refreshCheckpoints();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setImporting(false);
    }
  };

  return (
    <div className="flex h-full min-h-0 flex-1 overflow-hidden bg-[#10120f]">
      {/* Left: Post-Training + HF Import Controls */}
      <aside className="flex w-88 shrink-0 flex-col border-r border-zinc-800 bg-[#151814]">
        <div className="flex items-center justify-between border-b border-zinc-800 px-4 py-3">
          <span className="flex items-center gap-2 text-xs font-semibold text-zinc-200">
            <Sparkles className="h-4 w-4 text-[#9aae9c]" />
            {t("Post-Training & Open-Weight Import")}
          </span>
          <button
            type="button"
            onClick={refreshCheckpoints}
            className="rounded p-1 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </button>
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto p-4">
          <label className="block">
            <span className="mb-1 block text-[14px] text-zinc-400">{t("Base Checkpoint")}</span>
            <select
              value={selectedCkpt}
              onChange={(e) => setSelectedCkpt(e.target.value)}
              className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-2 py-1.5 font-mono text-xs text-zinc-100"
            >
              {checkpoints.length === 0 ? (
                <option value="">{t("No checkpoints. Run Pretrain or Import HF.")}</option>
              ) : (
                checkpoints.map((c) => (
                  <option key={c.path} value={c.path}>
                    {c.id} (step {c.step})
                  </option>
                ))
              )}
            </select>
          </label>

          {/* Method Switcher */}
          <div>
            <span className="mb-1 block text-[14px] text-zinc-400">{t("Alignment Method")}</span>
            <div className="grid grid-cols-3 gap-1">
              {(["sft", "dpo", "grpo"] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => setMethod(m)}
                  className={`rounded border py-1.5 font-mono text-xs transition ${
                    method === m
                      ? "border-[#9aae9c]/70 bg-[#7d9180]/15 text-[#c9d6c9]"
                      : "border-zinc-800 bg-zinc-950 text-zinc-400 hover:text-zinc-200"
                  }`}
                >
                  {m}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <label className="block">
              <span className="mb-1 block text-[14px] text-zinc-400">{t("Steps")}</span>
              <input
                type="number"
                min={1}
                max={1000}
                value={steps}
                onChange={(e) => setSteps(Math.max(1, Number(e.target.value) || 10))}
                className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-2 py-1.5 font-mono text-xs text-zinc-100"
              />
            </label>
            <label className="block">
              <span className="mb-1 block text-[14px] text-zinc-400">{t("Learning Rate")}</span>
              <input
                type="number"
                step={0.0002}
                value={lr}
                onChange={(e) => setLr(Math.max(1e-6, Number(e.target.value) || 1e-4))}
                className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-2 py-1.5 font-mono text-xs text-zinc-100"
              />
            </label>
          </div>

          <div className="grid grid-cols-3 gap-2">
            <label className="block">
              <span className="mb-1 block text-[14px] text-zinc-400">{t("LoRA Rank")}</span>
              <input
                type="number"
                min={0}
                max={128}
                value={loraRank}
                onChange={(e) => setLoraRank(Math.max(0, Number(e.target.value) || 0))}
                className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-2 py-1.5 font-mono text-xs text-zinc-100"
              />
            </label>
            <label className="block">
              <span className="mb-1 block text-[14px] text-zinc-400">{t("LoRA Alpha")}</span>
              <input
                type="number"
                min={1}
                value={loraAlpha}
                onChange={(e) => setLoraAlpha(Math.max(1, Number(e.target.value) || 16))}
                className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-2 py-1.5 font-mono text-xs text-zinc-100"
              />
            </label>
            <label className="block">
              <span className="mb-1 block text-[14px] text-zinc-400">{t("Device")}</span>
              <select
                value={device}
                onChange={(e) => setDevice(e.target.value as "auto" | "cuda" | "mps" | "cpu")}
                className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-1.5 py-1.5 font-mono text-xs text-zinc-100"
              >
                <option value="auto">Auto</option>
                <option value="mps">MPS</option>
                <option value="cpu">CPU</option>
                <option value="cuda">CUDA</option>
              </select>
            </label>
          </div>

          {method === "dpo" && (
            <label className="block">
              <span className="mb-1 block text-[14px] text-zinc-400">{t("DPO Beta (β)")}</span>
              <input
                type="number"
                step={0.05}
                value={beta}
                onChange={(e) => setBeta(Math.max(0.01, Number(e.target.value) || 0.1))}
                className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-2 py-1.5 font-mono text-xs text-zinc-100"
              />
            </label>
          )}

          {method === "grpo" && (
            <label className="block">
              <span className="mb-1 block text-[14px] text-zinc-400">{t("GRPO Group Rollouts (G)")}</span>
              <input
                type="number"
                min={2}
                max={16}
                value={groupSize}
                onChange={(e) => setGroupSize(Math.max(2, Number(e.target.value) || 4))}
                className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-2 py-1.5 font-mono text-xs text-zinc-100"
              />
            </label>
          )}

          <button
            type="button"
            disabled={!selectedCkpt || running}
            onClick={handleRun}
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-[#7d9180] py-2 text-xs font-semibold text-white transition hover:bg-[#9aae9c] disabled:opacity-40"
          >
            {running ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
            {t("Run {mode}", { mode: loraRank > 0 ? `LoRA-${method.toUpperCase()}` : `Full ${method.toUpperCase()}` })}
          </button>

          {/* Hugging Face Open-Weight Importer */}
          <div className="space-y-2 border-t border-zinc-800 pt-3">
            <div className="text-[14px] font-semibold text-zinc-400">
              {t("Import HF Open-Weight (`source: pretrained`)")}
            </div>
            <input
              type="text"
              value={hfSource}
              onChange={(e) => setHfSource(e.target.value)}
              placeholder={t("Local HF dir or repo (Llama / Qwen / Mistral)")}
              className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100 outline-none focus:border-[#bd8f3a]"
            />
            <button
              type="button"
              disabled={!hfSource.trim() || importing}
              onClick={handleImportHf}
              className="flex w-full items-center justify-center gap-1.5 rounded-md border border-zinc-700 bg-zinc-900 py-1.5 text-xs text-zinc-200 hover:border-[#bd8f3a]/60 disabled:opacity-40"
            >
              {importing ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Download className="h-3.5 w-3.5" />
              )}
              {t("Import into Mold Checkpoint")}
            </button>
            {importRes && (
              <div className="space-y-1.5">
                <div className="rounded-md border border-emerald-500/30 bg-emerald-500/10 p-2 font-mono text-[13px] text-emerald-200">
                  {t("Imported {name} ({count} tensors)", { name: importRes.architecture_name, count: importRes.mapped_tensors })}
                </div>
                {importRes.warnings && importRes.warnings.length > 0 && (
                  <div className="rounded-md border border-amber-500/40 bg-amber-500/10 p-2 font-mono text-[13px] text-amber-200">
                    {importRes.warnings.map((w, i) => (
                      <div key={i}>⚠ {w}</div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>

          {error && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-2.5 font-mono text-xs text-rose-300">
              {error}
            </div>
          )}
        </div>
      </aside>

      {/* Right: Post-Training Telemetry */}
      <div className="flex min-w-0 flex-1 flex-col overflow-y-auto p-6">
        <div className="mx-auto w-full max-w-4xl space-y-5">
          <div>
            <h2 className="text-base font-semibold text-zinc-100">
              {t("Post-Training Workbench (Native LoRA · SFT · DPO · GRPO)")}
            </h2>
            <p className="mt-0.5 text-xs text-zinc-400">
              {t("Fine-tune any from-scratch or imported open-weight checkpoint. LoRA automatically saves both")}{" "}
              <code className="text-[#b8c7b9]">adapter.safetensors</code>{" "}
              {t("and a lossless merged checkpoint.")}
            </p>
          </div>

          {result ? (
            <>
              <div className="flex items-center justify-between rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-4">
                <div className="flex items-center gap-2.5">
                  <CheckCircle2 className="h-5 w-5 text-emerald-400" />
                  <div>
                    <div className="text-sm font-semibold text-emerald-200">
                      {t("{method} Complete ({sec}s on {device})", { method: result.method.toUpperCase(), sec: result.elapsed_sec, device: result.device })}
                    </div>
                    <div className="font-mono text-[14px] text-zinc-300">
                      {result.checkpoint_dir}
                    </div>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => onCompareInEval(selectedCkpt, result.checkpoint_dir)}
                    className="rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:border-[#bd8f3a]/60"
                  >
                    {t("Regression Diff")}
                  </button>
                  <button
                    type="button"
                    onClick={() => onOpenPlayground(result.checkpoint_dir)}
                    className="flex items-center gap-1 rounded-lg bg-emerald-500 px-3 py-1.5 text-xs font-semibold text-zinc-950 hover:bg-emerald-400"
                  >
                    {t("Playground")}
                    <ArrowRight className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-4 gap-3">
                {[
                  {
                    label: t("Loss Change"),
                    value: `${result.initial_loss.toFixed(3)} → ${result.final_loss.toFixed(3)}`,
                    sub: t("{count} steps", { count: result.steps_completed }),
                  },
                  {
                    label:
                      result.method === "dpo"
                        ? t("Reward Margin")
                        : result.method === "grpo"
                          ? t("Mean Reward")
                          : t("Mode"),
                    value:
                      result.method === "sft"
                        ? t("Masked CE")
                        : result.final_aux_metric.toFixed(3),
                    sub:
                      result.method === "grpo" && result.metrics.length > 0
                        ? `KL=${result.metrics[result.metrics.length - 1].kl_div?.toFixed(4)}`
                        : t("final step"),
                  },
                  {
                    label: t("LoRA Trainable"),
                    value: result.lora ? `${result.lora.trainable_pct.toFixed(2)}%` : "100%",
                    sub: result.lora
                      ? t("r={rank} ({modules} layers)", { rank: result.lora.rank, modules: result.lora.adapted_modules })
                      : t("Full fine-tuning"),
                  },
                  {
                    label: t("Device / Time"),
                    value: `${result.elapsed_sec}s`,
                    sub: result.device,
                  },
                ].map((c) => (
                  <div
                    key={c.label}
                    className="rounded-xl border border-zinc-800 bg-[#1a1d19] p-3.5"
                  >
                    <div className="text-[13px] font-semibold text-zinc-400">
                      {c.label}
                    </div>
                    <div className="mt-1 font-mono text-base font-semibold text-zinc-100 tabular-nums">
                      {c.value}
                    </div>
                    <div className="font-mono text-[13px] text-zinc-400">{c.sub}</div>
                  </div>
                ))}
              </div>

              <PostTrainCurve metrics={result.metrics} method={result.method} />
            </>
          ) : (
            <div className="flex h-64 items-center justify-center rounded-xl border border-dashed border-zinc-800 bg-[#1a1d19]/50 text-xs text-zinc-500">
              {t("Select a checkpoint on the left and run LoRA-SFT, DPO, or GRPO to view alignment curves.")}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
