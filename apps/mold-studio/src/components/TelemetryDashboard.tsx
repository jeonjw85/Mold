import { useState, type ReactNode } from "react";
import {
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Gauge,
  Info,
  MemoryStick,
  XCircle,
} from "lucide-react";
import { GIB, fmtBytes, fmtHours, fmtNum, fmtSeqLen } from "../format";
import { useI18n } from "../i18n";
import type { AnalysisReport, ContextSweepPoint, TrainingSimConfig } from "../types";

interface TelemetryDashboardProps {
  report: AnalysisReport | null;
  sim: TrainingSimConfig;
  onSimChange: (next: TrainingSimConfig) => void;
}

const SEQ_OPTIONS = [512, 1024, 2048, 4096, 8192, 16384, 32768];

function TelemetrySection({
  title,
  icon,
  right,
  defaultOpen = false,
  children,
}: {
  title: string;
  icon?: ReactNode;
  right?: ReactNode;
  defaultOpen?: boolean;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <section className="border-b border-zinc-800/70">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between gap-3 px-4 py-2.5 text-left transition hover:bg-zinc-800/25"
      >
        <span className="flex items-center gap-2 text-xs font-semibold text-zinc-200">
          {icon}
          {title}
        </span>
        <span className="flex items-center gap-2">
          {right && <span className="font-mono text-[13px] text-zinc-400 tabular-nums">{right}</span>}
          <ChevronRight
            className={`h-3.5 w-3.5 text-zinc-500 transition-transform ${open ? "rotate-90" : ""}`}
          />
        </span>
      </button>
      {open && <div className="px-4 pb-4">{children}</div>}
    </section>
  );
}

function ContextScalingChart({
  points,
  activeSeqLen,
}: {
  points: ContextSweepPoint[];
  activeSeqLen: number;
}) {
  const { t } = useI18n();
  const [mode, setMode] = useState<"cache" | "quad">("cache");
  if (points.length === 0) return null;

  const w = 360;
  const h = 128;
  const padL = 44;
  const padR = 12;
  const padT = 14;
  const padB = 22;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const values = points.map((pt) =>
    mode === "cache" ? pt.kv_cache_bytes + pt.ssm_state_bytes : pt.attention_quad_share_pct,
  );
  const maxVal = Math.max(...values, mode === "cache" ? 1024 : 5);

  const coords = points.map((pt, i) => {
    const x = padL + (i / Math.max(1, points.length - 1)) * plotW;
    const val = values[i];
    const y = padT + plotH - (val / maxVal) * plotH;
    return { x, y, pt, val };
  });

  const linePath = coords
    .map((c, i) => `${i === 0 ? "M" : "L"} ${c.x.toFixed(1)} ${c.y.toFixed(1)}`)
    .join(" ");
  const areaPath = `${linePath} L ${coords[coords.length - 1].x.toFixed(1)} ${(padT + plotH).toFixed(1)} L ${coords[0].x.toFixed(1)} ${(padT + plotH).toFixed(1)} Z`;

  const strokeColor = mode === "cache" ? "#d2a148" : "#8fa692";

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-end">
        <div className="flex rounded border border-zinc-800 bg-zinc-950 p-0.5 text-[13px]">
          <button
            type="button"
            onClick={() => setMode("cache")}
            className={`rounded px-1.5 py-0.5 transition ${
              mode === "cache" ? "bg-[#bd8f3a]/20 text-[#dfb86c]" : "text-zinc-400"
            }`}
          >
            {t("KV+SSM Cache")}
          </button>
          <button
            type="button"
            onClick={() => setMode("quad")}
            className={`rounded px-1.5 py-0.5 transition ${
              mode === "quad" ? "bg-[#7d9180]/20 text-[#b8c7b9]" : "text-zinc-400"
            }`}
          >
            {t("Attn O(L²) %")}
          </button>
        </div>
      </div>

      <svg viewBox={`0 0 ${w} ${h}`} className="h-32 w-full">
        {/* Horizontal gridlines */}
        {[0, 0.5, 1].map((t) => {
          const y = padT + plotH * (1 - t);
          const tickVal = maxVal * t;
          const label =
            mode === "cache" ? fmtBytes(tickVal) : `${tickVal.toFixed(0)}%`;
          return (
            <g key={t}>
              <line
                x1={padL}
                y1={y}
                x2={w - padR}
                y2={y}
                stroke="#262b24"
                strokeDasharray="2 3"
              />
              <text
                x={padL - 5}
                y={y + 3}
                textAnchor="end"
                fill="#7f867b"
                fontSize="8.5"
                fontFamily="monospace"
              >
                {label}
              </text>
            </g>
          );
        })}

        <path d={areaPath} fill={strokeColor} fillOpacity="0.12" />
        <path d={linePath} fill="none" stroke={strokeColor} strokeWidth="2" />

        {coords.map(({ x, y, pt, val }) => {
          const isCurrent = pt.seq_len === activeSeqLen;
          return (
            <g key={pt.seq_len}>
              {isCurrent && (
                <line
                  x1={x}
                  y1={padT}
                  x2={x}
                  y2={padT + plotH}
                  stroke={strokeColor}
                  strokeOpacity="0.4"
                  strokeDasharray="3 2"
                />
              )}
              <circle
                cx={x}
                cy={y}
                r={isCurrent ? 4.2 : 2.8}
                fill={isCurrent ? "#f7f6ef" : strokeColor}
                stroke={strokeColor}
                strokeWidth="1.5"
              >
                <title>
                  L={pt.seq_len}:{" "}
                  {mode === "cache" ? fmtBytes(val) : `${val.toFixed(1)}% of fwd FLOPs`}
                </title>
              </circle>
              <text
                x={x}
                y={h - 5}
                textAnchor="middle"
                fill={isCurrent ? "#e5e4dc" : "#7f867b"}
                fontSize="8.5"
                fontFamily="monospace"
                fontWeight={isCurrent ? "700" : "400"}
              >
                {fmtSeqLen(pt.seq_len)}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function TelemetryDashboard({ report, sim, onSimChange }: TelemetryDashboardProps) {
  const { t } = useI18n();
  const [collapsed, setCollapsed] = useState(false);

  if (!report) {
    return (
      <aside className="flex h-full w-[420px] shrink-0 items-center justify-center border-l border-zinc-800 bg-[#151814] text-xs text-zinc-500 xl:w-[460px]">
        {t("Loading pre-flight telemetry…")}
      </aside>
    );
  }

  const { parameters: p, flops: f, memory: m, scaling: s } = report;
  const activePct = (p.active_params / Math.max(1, p.total_params)) * 100;

  if (collapsed) {
    return (
      <aside className="flex h-full w-10 shrink-0 flex-col items-center gap-2 border-l border-zinc-800/90 bg-[#151814] py-2">
        <button
          type="button"
          onClick={() => setCollapsed(false)}
          title={t("Expand telemetry")}
          className="rounded p-1 text-zinc-500 transition hover:bg-zinc-800/60 hover:text-zinc-200"
        >
          <ChevronLeft className="h-3.5 w-3.5" />
        </button>
        <Gauge className="h-3.5 w-3.5 text-[#d2a148]" />
        <span className="font-mono text-[13px] text-zinc-500 [writing-mode:vertical-rl]">
          {t("Telemetry")}
        </span>
      </aside>
    );
  }

  const vramSegments = [
    { label: "Weights", bytes: m.weights_bytes, color: "bg-[#d2a148]" },
    { label: "Grads", bytes: m.gradients_bytes, color: "bg-sky-500" },
    { label: "Optimizer", bytes: m.optimizer_bytes, color: "bg-[#7d9180]" },
    { label: "Activations", bytes: m.activations_bytes, color: "bg-amber-400" },
    { label: "Logits CE", bytes: m.logits_buffer_bytes, color: "bg-rose-400" },
    { label: "Overhead", bytes: m.runtime_overhead_bytes, color: "bg-zinc-500" },
  ];

  const paramSegments = [
    { label: "Emb/Head", count: p.token_embedding + p.pos_embedding + p.lm_head, color: "bg-[#d2a148]" },
    { label: "Attn/MLA/SSM", count: p.attention + p.mla + p.ssm, color: "bg-[#9aae9c]" },
    {
      label: "FFN Active",
      count: p.ffn_dense + p.ffn_moe_router + p.ffn_moe_routed_active + p.ffn_moe_shared,
      color: "bg-emerald-400",
    },
    {
      label: "MoE Inactive",
      count: p.ffn_moe_routed_total - p.ffn_moe_routed_active,
      color: "bg-amber-500/70",
    },
  ].filter((seg) => seg.count > 0);

  return (
    <aside className="flex h-full w-[420px] shrink-0 flex-col border-l border-zinc-800/90 bg-[#151814] xl:w-[460px]">
      <div className="flex items-center justify-between border-b border-zinc-800 px-4 py-2.5">
        <div className="flex items-center gap-2 text-xs font-semibold text-zinc-200">
          <Gauge className="h-3.5 w-3.5 text-[#d2a148]" />
          {t("Pre-Flight Telemetry")}
        </div>
        <div className="flex items-center gap-1.5">
          <span className="font-mono text-[13px] text-zinc-400 tabular-nums">
            {report.total_layers}L · L={f.seq_len}
          </span>
          <button
            type="button"
            onClick={() => setCollapsed(true)}
            title={t("Collapse telemetry")}
            className="rounded p-1 text-zinc-500 transition hover:bg-zinc-800/60 hover:text-zinc-200"
          >
            <ChevronRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto">
        {report.diagnostics.length > 0 && (
          <div className="space-y-1.5 border-b border-zinc-800/70 px-4 py-3">
            {report.diagnostics.map((d, i) => {
              const style =
                d.severity === "error"
                  ? "border-rose-500/40 bg-rose-500/10 text-rose-200"
                  : d.severity === "warning"
                    ? "border-amber-500/35 bg-amber-500/10 text-amber-200"
                    : "border-[#bd8f3a]/30 bg-[#bd8f3a]/10 text-[#e9d1a0]";
              const Icon =
                d.severity === "error"
                  ? XCircle
                  : d.severity === "warning"
                    ? AlertTriangle
                    : Info;
              return (
                <div
                  key={`${d.code}-${i}`}
                  className={`rounded border px-2.5 py-2 text-[14px] ${style}`}
                >
                  <div className="flex items-start gap-1.5">
                    <Icon className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                    <div className="min-w-0 flex-1">
                      <div className="font-mono text-[13px] opacity-80">
                        [{d.code}] {d.location}
                      </div>
                      <div className="mt-0.5 leading-snug">{d.message}</div>
                      {d.suggestion && (
                        <div className="mt-1 text-[13px] opacity-80">→ {d.suggestion}</div>
                      )}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}

        {/* Summary: three essential metrics */}
        <section className="divide-y divide-zinc-800/60 border-b border-zinc-800/70 px-4">
          <div className="flex items-center justify-between gap-3 py-2.5">
            <div className="min-w-0">
              <div className="text-[14px] text-zinc-400"> {t("Total / Active Params")}</div>
              <div className="mt-0.5 font-mono text-[13px] text-emerald-400 tabular-nums">
                {t("{n} active ({pct}%)", { n: fmtNum(p.active_params), pct: activePct.toFixed(0) })}
              </div>
            </div>
            <div className="shrink-0 font-mono text-sm font-semibold text-zinc-100 tabular-nums">
              {fmtNum(p.total_params)}
            </div>
          </div>

          <div className="flex items-center justify-between gap-3 py-2.5">
            <div className="min-w-0">
              <div className="text-[14px] text-zinc-400"> {t("Training VRAM / Dev")}</div>
              <div className="mt-0.5 font-mono text-[13px] text-zinc-500 tabular-nums">
                {t("Inf:")} {fmtBytes(m.total_inference_bytes_at_seq_len)}
              </div>
            </div>
            <div className="shrink-0 font-mono text-sm font-semibold text-[#dfb86c] tabular-nums">
              {(m.total_training_bytes / GIB).toFixed(2)} GiB
            </div>
          </div>

          <div className="flex items-center justify-between gap-3 py-2.5">
            <div className="min-w-0">
              <div className="text-[14px] text-zinc-400">
                {t("KV + SSM State (L={ctx})", { ctx: fmtSeqLen(f.seq_len) })}
              </div>
              <div className="mt-0.5 font-mono text-[13px] text-zinc-500 tabular-nums">
                {fmtBytes(m.kv_cache_bytes_per_token)}{t("/tok KV")}
              </div>
            </div>
            <div className="shrink-0 font-mono text-sm font-semibold text-zinc-100 tabular-nums">
              {fmtBytes(m.kv_cache_bytes_at_seq_len + m.ssm_state_bytes)}
            </div>
          </div>
        </section>

        <TelemetrySection
          title={t("Training Simulation")}
          icon={<Gauge className="h-3.5 w-3.5 text-[#d2a148]" />}
          right={`Chinchilla: ${fmtNum(s.chinchilla_optimal_tokens)} tok`}
          defaultOpen
        >
          <div className="space-y-2">
            <div className="mb-3 flex items-center justify-between border-b border-zinc-800/50 pb-2 text-[14px]">
              <span className="text-zinc-400">{t("Train FLOPs / Token")}</span>
              <span className="font-mono text-zinc-200 tabular-nums">
                {fmtNum(f.total_train_flops_per_token)}{" "}
                <span className="text-zinc-500">
                  ({f.exact_to_6n_ratio.toFixed(2)}× 6N)
                </span>
              </span>
            </div>

            <div className="grid grid-cols-3 gap-2">
              <label className="block">
                <span className="mb-1 block text-[13px] text-zinc-400"> {t("Precision")}</span>
                <select
                  value={sim.precision}
                  onChange={(e) =>
                    onSimChange({
                      ...sim,
                      precision: e.target.value as TrainingSimConfig["precision"],
                    })
                  }
                  className="w-full rounded border border-zinc-800 bg-zinc-950 px-1.5 py-1 font-mono text-[14px] text-zinc-100"
                >
                  <option value="bf16">BF16</option>
                  <option value="fp16">FP16</option>
                  <option value="fp32">FP32</option>
                </select>
              </label>

              <label className="block">
                <span className="mb-1 block text-[13px] text-zinc-400"> {t("Optimizer")}</span>
                <select
                  value={sim.optimizer}
                  onChange={(e) =>
                    onSimChange({
                      ...sim,
                      optimizer: e.target.value as TrainingSimConfig["optimizer"],
                    })
                  }
                  className="w-full rounded border border-zinc-800 bg-zinc-950 px-1.5 py-1 font-mono text-[14px] text-zinc-100"
                >
                  <option value="adamw">AdamW</option>
                  <option value="adamw_8bit">8-bit AdamW</option>
                  <option value="sgd">SGD</option>
                </select>
              </label>

              <label className="block">
                <span className="mb-1 block text-[13px] text-zinc-400"> {t("Act. Ckpt")}</span>
                <select
                  value={sim.activation_checkpointing}
                  onChange={(e) =>
                    onSimChange({
                      ...sim,
                      activation_checkpointing:
                        e.target.value as TrainingSimConfig["activation_checkpointing"],
                    })
                  }
                  className="w-full rounded border border-zinc-800 bg-zinc-950 px-1.5 py-1 font-mono text-[14px] text-zinc-100"
                >
                  <option value="none">{t("None")}</option>
                  <option value="selective">{t("Selective")}</option>
                  <option value="full">{t("Full")}</option>
                </select>
              </label>
            </div>

            <div className="grid grid-cols-4 gap-2">
              <label className="block">
                <span className="mb-1 block text-[13px] text-zinc-400"> {t("Seq Len")}</span>
                <select
                  value={sim.seq_len ?? f.seq_len}
                  onChange={(e) => onSimChange({ ...sim, seq_len: Number(e.target.value) })}
                  className="w-full rounded border border-zinc-800 bg-zinc-950 px-1.5 py-1 font-mono text-[14px] text-zinc-100"
                >
                  {Array.from(
                    new Set([
                      ...SEQ_OPTIONS,
                      f.seq_len,
                      ...(sim.seq_len ? [sim.seq_len] : []),
                    ]),
                  )
                    .sort((a, b) => a - b)
                    .map((v) => (
                      <option key={v} value={v}>
                        {fmtSeqLen(v)}
                      </option>
                    ))}
                </select>
              </label>

              <label className="block">
                <span className="mb-1 block text-[13px] text-zinc-400"> {t("Batch")}</span>
                <input
                  type="number"
                  min={1}
                  max={256}
                  value={sim.micro_batch_size}
                  onChange={(e) =>
                    onSimChange({
                      ...sim,
                      micro_batch_size: Math.max(1, Number(e.target.value) || 1),
                    })
                  }
                  className="w-full rounded border border-zinc-800 bg-zinc-950 px-1.5 py-1 font-mono text-[14px] text-zinc-100 tabular-nums"
                />
              </label>

              <label className="block">
                <span className="mb-1 block text-[13px] text-zinc-400"> {t("DP / TP")}</span>
                <div className="flex gap-1">
                  <input
                    type="number"
                    min={1}
                    max={64}
                    aria-label="Data Parallel"
                    value={sim.parallelism.dp}
                    onChange={(e) =>
                      onSimChange({
                        ...sim,
                        parallelism: {
                          ...sim.parallelism,
                          dp: Math.max(1, Number(e.target.value) || 1),
                        },
                      })
                    }
                    className="w-1/2 rounded border border-zinc-800 bg-zinc-950 px-1 py-1 text-center font-mono text-[14px] text-zinc-100"
                  />
                  <input
                    type="number"
                    min={1}
                    max={16}
                    aria-label="Tensor Parallel"
                    value={sim.parallelism.tp}
                    onChange={(e) =>
                      onSimChange({
                        ...sim,
                        parallelism: {
                          ...sim.parallelism,
                          tp: Math.max(1, Number(e.target.value) || 1),
                        },
                      })
                    }
                    className="w-1/2 rounded border border-zinc-800 bg-zinc-950 px-1 py-1 text-center font-mono text-[14px] text-zinc-100"
                  />
                </div>
              </label>

              <label className="block">
                <span className="mb-1 block text-[13px] text-zinc-400"> {t("ZeRO")}</span>
                <select
                  value={sim.parallelism.zero_stage}
                  onChange={(e) =>
                    onSimChange({
                      ...sim,
                      parallelism: {
                        ...sim.parallelism,
                        zero_stage: Number(e.target.value) as 0 | 1 | 2 | 3,
                      },
                    })
                  }
                  className="w-full rounded border border-zinc-800 bg-zinc-950 px-1.5 py-1 font-mono text-[14px] text-zinc-100"
                >
                  <option value={0}>0 (DDP)</option>
                  <option value={1}>1 (Opt)</option>
                  <option value={2}>2 (Grad)</option>
                  <option value={3}>3 (FSDP)</option>
                </select>
              </label>
            </div>

            <label className="flex cursor-pointer items-center justify-between pt-0.5 text-[14px] text-zinc-300">
              <span>{t("FlashAttention / SDPA Memory-Efficient")}</span>
              <input
                type="checkbox"
                checked={sim.flash_attention}
                onChange={(e) => onSimChange({ ...sim, flash_attention: e.target.checked })}
                className="h-3.5 w-3.5 accent-[#d2a148]"
              />
            </label>
          </div>
        </TelemetrySection>

        <TelemetrySection
          title={t("VRAM Breakdown")}
          icon={<MemoryStick className="h-3.5 w-3.5 text-[#d2a148]" />}
          right={fmtBytes(m.total_training_bytes)}
        >
          <div className="space-y-2">
            <div className="flex h-3 w-full overflow-hidden rounded-full bg-zinc-900">
              {vramSegments.map((seg) => {
                const pct = (seg.bytes / Math.max(1, m.total_training_bytes)) * 100;
                return (
                  <div
                    key={seg.label}
                    style={{ width: `${pct}%` }}
                    className={`${seg.color} transition-all duration-300`}
                    title={`${seg.label}: ${fmtBytes(seg.bytes)} (${pct.toFixed(1)}%)`}
                  />
                );
              })}
            </div>

            <div className="grid grid-cols-2 gap-x-3 gap-y-1 pt-1">
              {vramSegments.map((seg) => {
                const pct = (seg.bytes / Math.max(1, m.total_training_bytes)) * 100;
                return (
                  <div
                    key={seg.label}
                    className="flex items-center justify-between font-mono text-[13px] tabular-nums"
                  >
                    <span className="flex items-center gap-1.5 text-zinc-400">
                      <span className={`h-2 w-2 rounded-full ${seg.color}`} />
                      {seg.label}
                    </span>
                    <span className="text-zinc-200">
                      {fmtBytes(seg.bytes)}{" "}
                      <span className="text-zinc-500">({pct.toFixed(0)}%)</span>
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </TelemetrySection>

        <TelemetrySection
          title={t("Context Scaling (512 → 32K)")}
          right={`L=${fmtSeqLen(f.seq_len)}`}
        >
          <ContextScalingChart points={report.context_sweep} activeSeqLen={f.seq_len} />
        </TelemetrySection>

        <TelemetrySection
          title={t("Parameter Distribution")}
          right={p.total_params.toLocaleString()}
        >
          <div className="space-y-2">
            <div className="flex h-2.5 w-full overflow-hidden rounded-full bg-zinc-900">
              {paramSegments.map((seg) => {
                const pct = (seg.count / Math.max(1, p.total_params)) * 100;
                return (
                  <div
                    key={seg.label}
                    style={{ width: `${pct}%` }}
                    className={`${seg.color} transition-all duration-300`}
                    title={`${seg.label}: ${fmtNum(seg.count)} (${pct.toFixed(1)}%)`}
                  />
                );
              })}
            </div>
            <div className="flex flex-wrap gap-x-3 gap-y-1 font-mono text-[13px] tabular-nums">
              {paramSegments.map((seg) => (
                <span key={seg.label} className="flex items-center gap-1 text-zinc-300">
                  <span className={`h-2 w-2 rounded-full ${seg.color}`} />
                  {seg.label}: {fmtNum(seg.count)}
                </span>
              ))}
            </div>
          </div>
        </TelemetrySection>

        <TelemetrySection
          title={t("Hardware Fit")}
          icon={<Cpu className="h-3.5 w-3.5 text-[#9aae9c]" />}
          right={`MFU ${(sim.mfu * 100).toFixed(0)}% · ${fmtNum(s.configured_tokens)} tok`}
        >
          <div className="divide-y divide-zinc-800/80">
            {report.hardware_fits.map((fit) => {
              const barPct = Math.min(100, fit.training_vram_pct);
              return (
                <div key={fit.profile.id} className="py-2 first:pt-0 last:pb-0">
                  <div className="flex items-center justify-between text-[14px]">
                    <span className="font-medium text-zinc-200">
                      {fit.num_devices > 1 ? `${fit.num_devices}× ` : ""}
                      {fit.profile.name}
                    </span>
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono text-[13px] font-semibold ${
                        fit.fits_training
                          ? "bg-emerald-500/15 text-emerald-300"
                          : "bg-rose-500/15 text-rose-300"
                      }`}
                    >
                      {fit.fits_training ? t("FIT") : "OOM"} · {fit.training_vram_pct.toFixed(0)}%
                    </span>
                  </div>
                  <div className="mt-1 flex items-center gap-2">
                    <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-zinc-900">
                      <div
                        style={{ width: `${barPct}%` }}
                        className={`h-full transition-all ${
                          fit.fits_training
                            ? fit.training_vram_pct > 80
                              ? "bg-amber-400"
                              : "bg-emerald-400"
                            : "bg-rose-500"
                        }`}
                      />
                    </div>
                    <span className="font-mono text-[13px] text-zinc-400 tabular-nums">
                      {fmtNum(fit.estimated_tokens_per_sec, 1)} tok/s ·{" "}
                      {fmtHours(fit.estimated_train_hours)}
                      {fit.estimated_cloud_cost_usd !== null
                        ? ` · $${Math.round(fit.estimated_cloud_cost_usd)}`
                        : ""}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </TelemetrySection>
      </div>
    </aside>
  );
}
