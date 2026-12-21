import { useEffect, useState } from "react";
import {
  Activity,
  ArrowRight,
  CheckCircle2,
  Loader2,
  Package,
  Play,
  Square,
  XCircle,
} from "lucide-react";
import { api } from "../api";
import { fmtBytes, fmtNum } from "../format";
import type {
  ArchitectureSpec,
  CollectedDatasetInfo,
  TrainJobStatus,
  TrainStepEvent,
} from "../types";

interface TrainWorkbenchViewProps {
  spec: ArchitectureSpec;
  mlxAvailable: boolean;
  initialDatasetPath?: string | null;
  onOpenPlayground: (checkpointDir: string) => void;
}

function LossChart({ metrics }: { metrics: TrainStepEvent[] }) {
  if (metrics.length === 0) {
    return (
      <div className="flex h-44 items-center justify-center rounded-xl border border-slate-800 bg-[#121722] text-xs text-slate-500">
        Start a pretraining run to stream live Train / Val loss curves.
      </div>
    );
  }

  const w = 520;
  const h = 175;
  const padL = 44;
  const padR = 14;
  const padT = 16;
  const padB = 24;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const losses = metrics.flatMap((m) =>
    m.val_loss !== null ? [m.train_loss, m.val_loss] : [m.train_loss],
  );
  const minL = Math.max(0, Math.min(...losses) * 0.9);
  const maxL = Math.max(...losses, minL + 0.1) * 1.05;
  const maxStep = Math.max(metrics[metrics.length - 1].max_steps, metrics[metrics.length - 1].step);

  const toX = (step: number) => padL + ((step - 1) / Math.max(1, maxStep - 1)) * plotW;
  const toY = (val: number) => padT + plotH - ((val - minL) / Math.max(1e-6, maxL - minL)) * plotH;

  const trainPath = metrics
    .map((m, i) => `${i === 0 ? "M" : "L"} ${toX(m.step).toFixed(1)} ${toY(m.train_loss).toFixed(1)}`)
    .join(" ");

  const valPoints = metrics.filter((m) => m.val_loss !== null);
  const valPath = valPoints
    .map(
      (m, i) =>
        `${i === 0 ? "M" : "L"} ${toX(m.step).toFixed(1)} ${toY(m.val_loss as number).toFixed(1)}`,
    )
    .join(" ");

  return (
    <div className="rounded-xl border border-slate-800 bg-[#121722] p-3.5">
      <div className="mb-2 flex items-center justify-between">
        <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
          Training & Validation Loss
        </span>
        <div className="flex items-center gap-3 font-mono text-[10px]">
          <span className="flex items-center gap-1 text-cyan-300">
            <span className="h-2 w-2 rounded-full bg-cyan-400" />
            train_loss
          </span>
          <span className="flex items-center gap-1 text-amber-300">
            <span className="h-2 w-2 rounded-full bg-amber-400" />
            val_loss
          </span>
        </div>
      </div>

      <svg viewBox={`0 0 ${w} ${h}`} className="h-44 w-full">
        {[0, 0.5, 1].map((t) => {
          const y = padT + plotH * (1 - t);
          const v = minL + (maxL - minL) * t;
          return (
            <g key={t}>
              <line x1={padL} y1={y} x2={w - padR} y2={y} stroke="#1e293b" strokeDasharray="2 3" />
              <text
                x={padL - 6}
                y={y + 3}
                textAnchor="end"
                fill="#64748b"
                fontSize="9"
                fontFamily="monospace"
              >
                {v.toFixed(2)}
              </text>
            </g>
          );
        })}

        {metrics.length > 1 ? (
          <path d={trainPath} fill="none" stroke="#22d3ee" strokeWidth="2" />
        ) : (
          <circle
            cx={toX(metrics[0].step)}
            cy={toY(metrics[0].train_loss)}
            r="3.5"
            fill="#22d3ee"
          />
        )}
        {valPoints.length > 1 && (
          <path d={valPath} fill="none" stroke="#fbbf24" strokeWidth="1.75" strokeDasharray="4 3" />
        )}
        {valPoints.map((m) => (
          <circle
            key={m.step}
            cx={toX(m.step)}
            cy={toY(m.val_loss as number)}
            r="3.2"
            fill="#fbbf24"
          >
            <title>
              step {m.step}: val_loss={m.val_loss?.toFixed(4)}
            </title>
          </circle>
        ))}

        <text
          x={padL}
          y={h - 5}
          fill="#64748b"
          fontSize="9"
          fontFamily="monospace"
        >
          step 1
        </text>
        <text
          x={w - padR}
          y={h - 5}
          textAnchor="end"
          fill="#64748b"
          fontSize="9"
          fontFamily="monospace"
        >
          step {maxStep}
        </text>
      </svg>
    </div>
  );
}

function LrAndGradChart({ metrics }: { metrics: TrainStepEvent[] }) {
  if (metrics.length === 0) return null;

  const w = 520;
  const h = 135;
  const padL = 52;
  const padR = 14;
  const padT = 14;
  const padB = 22;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const maxLr = Math.max(...metrics.map((m) => m.lr), 1e-6);
  const maxStep = Math.max(metrics[metrics.length - 1].max_steps, metrics[metrics.length - 1].step);
  const toX = (step: number) => padL + ((step - 1) / Math.max(1, maxStep - 1)) * plotW;
  const toY = (val: number) => padT + plotH - (val / maxLr) * plotH;

  const lrPath = metrics
    .map((m, i) => `${i === 0 ? "M" : "L"} ${toX(m.step).toFixed(1)} ${toY(m.lr).toFixed(1)}`)
    .join(" ");

  return (
    <div className="rounded-xl border border-slate-800 bg-[#121722] p-3.5">
      <div className="mb-1.5 flex items-center justify-between">
        <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
          Learning Rate Schedule
        </span>
        <span className="font-mono text-[10px] text-violet-300">
          peak {maxLr.toExponential(1)}
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="h-32 w-full">
        {[0, 0.5, 1].map((t) => {
          const y = padT + plotH * (1 - t);
          return (
            <g key={t}>
              <line x1={padL} y1={y} x2={w - padR} y2={y} stroke="#1e293b" strokeDasharray="2 3" />
              <text
                x={padL - 6}
                y={y + 3}
                textAnchor="end"
                fill="#64748b"
                fontSize="8.5"
                fontFamily="monospace"
              >
                {(maxLr * t).toExponential(0)}
              </text>
            </g>
          );
        })}
        {metrics.length > 1 ? (
          <path d={lrPath} fill="none" stroke="#a78bfa" strokeWidth="2" />
        ) : (
          <circle cx={toX(metrics[0].step)} cy={toY(metrics[0].lr)} r="3.5" fill="#a78bfa" />
        )}
      </svg>
    </div>
  );
}

export function TrainWorkbenchView({
  spec,
  mlxAvailable,
  initialDatasetPath,
  onOpenPlayground,
}: TrainWorkbenchViewProps) {
  const [runName, setRunName] = useState(() => `${spec.name}-pretrain`);
  const [datasets, setDatasets] = useState<CollectedDatasetInfo[]>([]);
  const [selectedDataset, setSelectedDataset] = useState<string>(initialDatasetPath ?? "");
  const [smokeScale, setSmokeScale] = useState(true);
  const [backend, setBackend] = useState<"pytorch_local" | "mlx_local">(
    mlxAvailable ? "mlx_local" : "pytorch_local",
  );
  const [maxSteps, setMaxSteps] = useState(40);
  const [seqLen, setSeqLen] = useState(64);
  const [batchSize, setBatchSize] = useState(4);
  const [lr, setLr] = useState(0.002);
  const [schedule, setSchedule] = useState<"wsd" | "cosine" | "constant">("wsd");
  const [device, setDevice] = useState<"auto" | "cuda" | "mps" | "cpu">("auto");
  const [vocabSize, setVocabSize] = useState(1024);
  const [exportGguf, setExportGguf] = useState(true);
  const [corpusText, setCorpusText] = useState("");

  const [status, setStatus] = useState<TrainJobStatus | null>(null);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setRunName(`${spec.name}-pretrain`);
  }, [spec.name]);

  useEffect(() => {
    api
      .listDatasets()
      .then(setDatasets)
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (initialDatasetPath) setSelectedDataset(initialDatasetPath);
  }, [initialDatasetPath]);

  // Poll job status (fast 400ms while running, once on mount)
  useEffect(() => {
    let active = true;
    const poll = async () => {
      try {
        const s = await api.trainStatus();
        if (active) setStatus(s);
      } catch {
        // Ignore transient poll errors
      }
    };
    poll();
    const interval = window.setInterval(() => {
      if (status?.state === "running") poll();
    }, 400);
    return () => {
      active = false;
      window.clearInterval(interval);
    };
  }, [status?.state]);

  const handleStart = async () => {
    setStarting(true);
    setError(null);
    try {
      const next = await api.trainStart({
        spec,
        run_name: runName || "studio-run",
        max_steps: maxSteps,
        seq_len: seqLen,
        micro_batch_size: batchSize,
        lr,
        lr_schedule: schedule,
        backend,
        device,
        precision: "auto",
        vocab_size: vocabSize,
        corpus_text: corpusText.trim() ? corpusText : null,
        dataset_path: selectedDataset || null,
        use_sample_corpus: true,
        smoke_scale: smokeScale,
        export_gguf: exportGguf,
      });
      setStatus(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setStarting(false);
    }
  };

  const handleStop = async () => {
    setError(null);
    try {
      const next = await api.trainStop();
      setStatus(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const metrics = status?.metrics ?? [];
  const latest = metrics.length > 0 ? metrics[metrics.length - 1] : null;
  const samples = metrics.filter((m) => m.sample_text && m.sample_text.trim().length > 0);
  const isRunning = status?.state === "running";
  const pct = status && status.max_steps > 0 ? (status.step / status.max_steps) * 100 : 0;

  return (
    <div className="flex h-full min-h-0 flex-1 overflow-hidden bg-[#0b0e14]">
      {/* Left: Run Configuration */}
      <aside className="flex w-88 shrink-0 flex-col border-r border-slate-800 bg-[#0f131c]">
        <div className="flex items-center gap-2 border-b border-slate-800 px-4 py-3 text-xs font-semibold text-slate-200">
          <Activity className="h-4 w-4 text-cyan-400" />
          From-Scratch Pretrain Config
        </div>

        <div className="flex-1 space-y-3.5 overflow-y-auto p-4">
          <label className="block">
            <span className="mb-1 block text-[11px] text-slate-400">Run Name</span>
            <input
              type="text"
              value={runName}
              onChange={(e) => setRunName(e.target.value)}
              className="w-full rounded-md border border-slate-800 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-slate-100 outline-none focus:border-cyan-500"
            />
          </label>

          <label className="block">
            <span className="mb-1 block text-[11px] text-slate-400">Training Corpus</span>
            <select
              value={selectedDataset}
              onChange={(e) => setSelectedDataset(e.target.value)}
              className="w-full rounded-md border border-slate-800 bg-slate-950 px-2 py-1.5 font-mono text-xs text-slate-100"
            >
              <option value="">Built-in EN/KO/Code Starter Corpus</option>
              {datasets.map((ds) => (
                <option key={ds.path} value={ds.path}>
                  {ds.name} ({ds.num_docs} docs, {ds.source})
                </option>
              ))}
            </select>
          </label>

          {/* Smoke scale vs Exact spec */}
          <div className="rounded-lg border border-cyan-500/30 bg-cyan-500/5 p-2.5">
            <label className="flex cursor-pointer items-start gap-2">
              <input
                type="checkbox"
                checked={smokeScale}
                onChange={(e) => setSmokeScale(e.target.checked)}
                className="mt-0.5 h-3.5 w-3.5 accent-cyan-400"
              />
              <div>
                <div className="text-xs font-medium text-cyan-200">
                  Local Smoke-Test Scale (2L · d=128)
                </div>
                <div className="mt-0.5 text-[10px] leading-snug text-slate-400">
                  Preserves exact Mixer (Attn/MLA/SSM) & FFN (Dense/MoE) types from{" "}
                  <span className="font-mono text-slate-300">{spec.name}</span> for fast local Mac
                  prototyping. Uncheck to train exact dimensions.
                </div>
              </div>
            </label>
          </div>

          {/* Execution Backend Selector */}
          <div className="space-y-1">
            <span className="block text-[11px] text-slate-400">Training Backend</span>
            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                onClick={() => setBackend("pytorch_local")}
                className={`rounded-md border py-1.5 font-mono text-[11px] transition ${
                  backend === "pytorch_local"
                    ? "border-cyan-400/70 bg-cyan-500/15 text-cyan-200"
                    : "border-slate-800 bg-slate-950 text-slate-400 hover:text-slate-200"
                }`}
              >
                PyTorch (MPS/CUDA)
              </button>
              <button
                type="button"
                disabled={!mlxAvailable}
                onClick={() => setBackend("mlx_local")}
                title={mlxAvailable ? "Native Apple Silicon Metal MLX" : "Requires Apple Silicon macOS"}
                className={`rounded-md border py-1.5 font-mono text-[11px] transition disabled:opacity-35 ${
                  backend === "mlx_local"
                    ? "border-violet-400/70 bg-violet-500/15 text-violet-200"
                    : "border-slate-800 bg-slate-950 text-slate-400 hover:text-slate-200"
                }`}
              >
                Apple MLX
              </button>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <label className="block">
              <span className="mb-1 block text-[11px] text-slate-400">Max Steps</span>
              <input
                type="number"
                min={5}
                max={5000}
                value={maxSteps}
                onChange={(e) => setMaxSteps(Math.max(1, Number(e.target.value) || 10))}
                className="w-full rounded-md border border-slate-800 bg-slate-950 px-2 py-1.5 font-mono text-xs text-slate-100"
              />
            </label>
            <label className="block">
              <span className="mb-1 block text-[11px] text-slate-400">Seq Len</span>
              <input
                type="number"
                min={16}
                max={2048}
                step={16}
                value={seqLen}
                onChange={(e) => setSeqLen(Math.max(16, Number(e.target.value) || 64))}
                className="w-full rounded-md border border-slate-800 bg-slate-950 px-2 py-1.5 font-mono text-xs text-slate-100"
              />
            </label>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <label className="block">
              <span className="mb-1 block text-[11px] text-slate-400">Micro Batch</span>
              <input
                type="number"
                min={1}
                max={64}
                value={batchSize}
                onChange={(e) => setBatchSize(Math.max(1, Number(e.target.value) || 4))}
                className="w-full rounded-md border border-slate-800 bg-slate-950 px-2 py-1.5 font-mono text-xs text-slate-100"
              />
            </label>
            <label className="block">
              <span className="mb-1 block text-[11px] text-slate-400">Learning Rate</span>
              <input
                type="number"
                step={0.0005}
                value={lr}
                onChange={(e) => setLr(Math.max(1e-6, Number(e.target.value) || 1e-3))}
                className="w-full rounded-md border border-slate-800 bg-slate-950 px-2 py-1.5 font-mono text-xs text-slate-100"
              />
            </label>
          </div>

          <div className="grid grid-cols-3 gap-2">
            <label className="block">
              <span className="mb-1 block text-[11px] text-slate-400">Schedule</span>
              <select
                value={schedule}
                onChange={(e) => setSchedule(e.target.value as "wsd" | "cosine" | "constant")}
                className="w-full rounded-md border border-slate-800 bg-slate-950 px-1.5 py-1.5 font-mono text-xs text-slate-100"
              >
                <option value="wsd">WSD</option>
                <option value="cosine">Cosine</option>
                <option value="constant">Const</option>
              </select>
            </label>
            <label className="block">
              <span className="mb-1 block text-[11px] text-slate-400">Device</span>
              <select
                value={device}
                onChange={(e) => setDevice(e.target.value as "auto" | "cuda" | "mps" | "cpu")}
                className="w-full rounded-md border border-slate-800 bg-slate-950 px-1.5 py-1.5 font-mono text-xs text-slate-100"
              >
                <option value="auto">Auto</option>
                <option value="mps">MPS</option>
                <option value="cpu">CPU</option>
                <option value="cuda">CUDA</option>
              </select>
            </label>
            <label className="block">
              <span className="mb-1 block text-[11px] text-slate-400">Vocab</span>
              <select
                value={vocabSize}
                onChange={(e) => setVocabSize(Number(e.target.value))}
                className="w-full rounded-md border border-slate-800 bg-slate-950 px-1.5 py-1.5 font-mono text-xs text-slate-100"
              >
                {Array.from(
                  new Set(
                    smokeScale
                      ? [512, 1024, 2048, 4096]
                      : [512, 1024, 2048, 4096, 8192, 16384, 32768, spec.vocab_size].filter(
                          (v) => v >= 260 && v <= 65536,
                        ),
                  ),
                )
                  .sort((a, b) => a - b)
                  .map((v) => (
                    <option key={v} value={v}>
                      {v}
                    </option>
                  ))}
              </select>
            </label>
          </div>

          <label className="flex cursor-pointer items-center justify-between rounded-md border border-slate-800 bg-slate-950/60 px-2.5 py-1.5">
            <span className="text-xs text-slate-300">Auto-Export GGUF v3 (FP16)</span>
            <input
              type="checkbox"
              checked={exportGguf}
              onChange={(e) => setExportGguf(e.target.checked)}
              className="h-3.5 w-3.5 accent-cyan-400"
            />
          </label>

          <label className="block">
            <span className="mb-1 block text-[11px] text-slate-400">
              Extra Training Text (optional; appends to selected corpus)
            </span>
            <textarea
              rows={3}
              value={corpusText}
              onChange={(e) => setCorpusText(e.target.value)}
              placeholder="Optional custom training text…"
              className="w-full resize-none rounded-md border border-slate-800 bg-slate-950 p-2 font-mono text-xs text-slate-200 outline-none focus:border-cyan-500"
            />
          </label>

          {isRunning ? (
            <button
              type="button"
              onClick={handleStop}
              className="flex w-full items-center justify-center gap-2 rounded-lg border border-rose-500/50 bg-rose-500/15 py-2 text-xs font-semibold text-rose-200 hover:bg-rose-500/25"
            >
              <Square className="h-3.5 w-3.5" />
              Stop & Save Checkpoint
            </button>
          ) : (
            <button
              type="button"
              disabled={starting}
              onClick={handleStart}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-cyan-500 py-2 text-xs font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:opacity-50"
            >
              {starting ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
              Start From-Scratch Build
            </button>
          )}

          {error && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-2.5 font-mono text-xs text-rose-300">
              {error}
            </div>
          )}
        </div>
      </aside>

      {/* Right: Live Telemetry & Sample Generations */}
      <div className="flex min-w-0 flex-1 flex-col overflow-y-auto p-6">
        <div className="mx-auto w-full max-w-4xl space-y-4">
          {/* Status Banner */}
          <div className="rounded-xl border border-slate-800 bg-[#121722] p-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2.5">
                {isRunning && <Loader2 className="h-4 w-4 animate-spin text-cyan-400" />}
                {status?.state === "completed" && (
                  <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                )}
                {status?.state === "error" && <XCircle className="h-4 w-4 text-rose-400" />}
                <div>
                  <div className="text-sm font-semibold text-slate-100">
                    {status?.state === "idle" || !status
                      ? "Ready to Pretrain From Scratch"
                      : `${status.run_name} — ${status.state.toUpperCase()}`}
                  </div>
                  <div className="font-mono text-[11px] text-slate-400">
                    {status?.device ? `device=${status.device} · precision=${status.precision}` : ""}
                    {status?.total_params ? ` · ${fmtNum(status.total_params)} params` : ""}
                    {status?.error ? ` · ${status.error}` : ""}
                  </div>
                </div>
              </div>

              {status?.checkpoint_dir && (
                <button
                  type="button"
                  onClick={() => onOpenPlayground(status.checkpoint_dir as string)}
                  className="flex items-center gap-1.5 rounded-lg bg-emerald-500 px-3 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400"
                >
                  Open in Playground
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              )}
            </div>

            {status && status.max_steps > 0 && (
              <div className="mt-3">
                <div className="h-2 w-full overflow-hidden rounded-full bg-slate-900">
                  <div
                    style={{ width: `${Math.min(100, pct)}%` }}
                    className={`h-full transition-all duration-300 ${
                      status.state === "completed" ? "bg-emerald-400" : "bg-cyan-400"
                    }`}
                  />
                </div>
              </div>
            )}
          </div>

          {/* Live KPI Cards */}
          <div className="grid grid-cols-4 gap-3">
            {[
              {
                label: "Step Progress",
                value: status ? `${status.step} / ${status.max_steps}` : "0 / 0",
                sub: latest ? `${latest.elapsed_sec.toFixed(1)}s elapsed` : "—",
              },
              {
                label: "Train / Val Loss",
                value: latest ? latest.train_loss.toFixed(4) : "—",
                sub:
                  latest?.val_loss !== null && latest?.val_loss !== undefined
                    ? `val ${latest.val_loss.toFixed(4)}`
                    : "pending eval",
              },
              {
                label: "Throughput",
                value: latest ? `${fmtNum(latest.tokens_per_sec, 1)} tok/s` : "—",
                sub: latest ? `${fmtNum(latest.tokens_seen, 1)} tokens seen` : "—",
              },
              {
                label: "Grad Norm / LR",
                value: latest ? latest.grad_norm.toFixed(2) : "—",
                sub: latest ? `lr ${latest.lr.toExponential(1)}` : "—",
              },
            ].map((k) => (
              <div key={k.label} className="rounded-xl border border-slate-800 bg-[#121722] p-3">
                <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                  {k.label}
                </div>
                <div className="mt-1 font-mono text-lg font-semibold text-slate-100 tabular-nums">
                  {k.value}
                </div>
                <div className="font-mono text-[10px] text-slate-400">{k.sub}</div>
              </div>
            ))}
          </div>

          {/* Loss & LR Charts */}
          <LossChart metrics={metrics} />
          <LrAndGradChart metrics={metrics} />

          {/* Exported Artifacts */}
          {status && status.exports.length > 0 && (
            <div className="rounded-xl border border-slate-800 bg-[#121722] p-3.5">
              <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-300">
                <Package className="h-3.5 w-3.5 text-emerald-400" />
                Built Artifacts
              </div>
              <div className="space-y-1.5 font-mono text-xs">
                {status.exports.map((exp) => (
                  <div
                    key={exp.output_path}
                    className="flex items-center justify-between rounded-md border border-slate-800 bg-slate-950/60 px-3 py-1.5"
                  >
                    <span className="truncate text-slate-200">
                      <span className="mr-2 rounded bg-cyan-500/15 px-1.5 py-0.5 text-[10px] uppercase text-cyan-300">
                        {exp.format}
                      </span>
                      {exp.output_path}
                    </span>
                    <span className="ml-3 shrink-0 text-slate-400">
                      {fmtBytes(exp.size_bytes)} · {exp.tensor_count} tensors
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Periodic Sample Generations */}
          {samples.length > 0 && (
            <div className="rounded-xl border border-slate-800 bg-[#121722] p-3.5">
              <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
                Live Checkpoint Samples
              </div>
              <div className="space-y-2">
                {samples.slice(-5).map((s) => (
                  <div
                    key={s.step}
                    className="rounded-lg border border-slate-800/80 bg-slate-950/60 p-2.5 font-mono text-xs"
                  >
                    <div className="mb-1 text-[10px] text-cyan-400">
                      step {s.step} · loss={s.train_loss.toFixed(4)}
                    </div>
                    <div className="whitespace-pre-wrap text-slate-200">{s.sample_text}</div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
