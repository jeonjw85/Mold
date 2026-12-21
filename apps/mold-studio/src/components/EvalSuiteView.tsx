import { useCallback, useEffect, useState } from "react";
import { BarChart3, CheckCircle2, Loader2, Play, RefreshCw, XCircle } from "lucide-react";
import { api } from "../api";
import type { CheckpointInfo, EvalReport, RegressionComparison } from "../types";

interface EvalSuiteViewProps {
  initialCompare?: { base: string; candidate: string } | null;
}

export function EvalSuiteView({ initialCompare }: EvalSuiteViewProps) {
  const [checkpoints, setCheckpoints] = useState<CheckpointInfo[]>([]);
  const [mode, setMode] = useState<"single" | "compare">(initialCompare ? "compare" : "single");
  const [candidateCkpt, setCandidateCkpt] = useState(initialCompare?.candidate ?? "");
  const [baseCkpt, setBaseCkpt] = useState(initialCompare?.base ?? "");
  const [device, setDevice] = useState<"auto" | "cuda" | "mps" | "cpu">("auto");

  const [running, setRunning] = useState(false);
  const [singleReport, setSingleReport] = useState<EvalReport | null>(null);
  const [diffReport, setDiffReport] = useState<RegressionComparison | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const list = await api.listCheckpoints();
      setCheckpoints(list);
      if (initialCompare) {
        setBaseCkpt(initialCompare.base);
        setCandidateCkpt(initialCompare.candidate);
        setMode("compare");
      } else {
        if (!candidateCkpt && list.length > 0) setCandidateCkpt(list[0].path);
        if (!baseCkpt && list.length > 1) setBaseCkpt(list[1].path);
      }
    } catch {
      // ignore
    }
  }, [initialCompare, baseCkpt, candidateCkpt]);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const handleRun = async () => {
    if (!candidateCkpt) return;
    setRunning(true);
    setError(null);
    try {
      if (mode === "single") {
        const rep = await api.evalRun({ checkpoint_dir: candidateCkpt, device });
        setSingleReport(rep);
        setDiffReport(null);
      } else {
        if (!baseCkpt) return;
        const diff = await api.evalCompare({
          base_checkpoint: baseCkpt,
          candidate_checkpoint: candidateCkpt,
          device,
        });
        setDiffReport(diff);
        setSingleReport(null);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="flex h-full min-h-0 flex-1 overflow-hidden bg-[#0b0e14]">
      {/* Left: Eval Selector */}
      <aside className="flex w-84 shrink-0 flex-col border-r border-slate-800 bg-[#0f131c]">
        <div className="flex items-center justify-between border-b border-slate-800 px-4 py-3">
          <span className="flex items-center gap-2 text-xs font-semibold text-slate-200">
            <BarChart3 className="h-4 w-4 text-cyan-400" />
            Evaluation & Regression
          </span>
          <button
            type="button"
            onClick={refresh}
            className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </button>
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto p-4">
          <div className="grid grid-cols-2 gap-1">
            {(
              [
                { id: "single", label: "Single Eval" },
                { id: "compare", label: "Regression Diff" },
              ] as const
            ).map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => setMode(m.id)}
                className={`rounded border py-1.5 text-xs font-medium transition ${
                  mode === m.id
                    ? "border-cyan-400/70 bg-cyan-500/15 text-cyan-200"
                    : "border-slate-800 bg-slate-950 text-slate-400 hover:text-slate-200"
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>

          {mode === "compare" && (
            <label className="block">
              <span className="mb-1 block text-[11px] text-slate-400">Base Checkpoint</span>
              <select
                value={baseCkpt}
                onChange={(e) => setBaseCkpt(e.target.value)}
                className="w-full rounded-md border border-slate-800 bg-slate-950 px-2 py-1.5 font-mono text-xs text-slate-100"
              >
                {checkpoints.map((c) => (
                  <option key={c.path} value={c.path}>
                    {c.id} (step {c.step})
                  </option>
                ))}
              </select>
            </label>
          )}

          <label className="block">
            <span className="mb-1 block text-[11px] text-slate-400">
              {mode === "compare" ? "Candidate Checkpoint" : "Checkpoint"}
            </span>
            <select
              value={candidateCkpt}
              onChange={(e) => setCandidateCkpt(e.target.value)}
              className="w-full rounded-md border border-slate-800 bg-slate-950 px-2 py-1.5 font-mono text-xs text-slate-100"
            >
              {checkpoints.length === 0 ? (
                <option value="">No checkpoints yet</option>
              ) : (
                checkpoints.map((c) => (
                  <option key={c.path} value={c.path}>
                    {c.id} (step {c.step})
                  </option>
                ))
              )}
            </select>
          </label>

          <label className="block">
            <span className="mb-1 block text-[11px] text-slate-400">Device</span>
            <select
              value={device}
              onChange={(e) => setDevice(e.target.value as "auto" | "cuda" | "mps" | "cpu")}
              className="w-full rounded-md border border-slate-800 bg-slate-950 px-2 py-1.5 font-mono text-xs text-slate-100"
            >
              <option value="auto">Auto</option>
              <option value="mps">MPS</option>
              <option value="cpu">CPU</option>
              <option value="cuda">CUDA</option>
            </select>
          </label>

          <button
            type="button"
            disabled={!candidateCkpt || (mode === "compare" && !baseCkpt) || running}
            onClick={handleRun}
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-cyan-500 py-2 text-xs font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:opacity-40"
          >
            {running ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
            {mode === "compare" ? "Run Regression Diff" : "Run Evaluation Suite"}
          </button>

          {error && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-2.5 font-mono text-xs text-rose-300">
              {error}
            </div>
          )}
        </div>
      </aside>

      {/* Right: Eval Results */}
      <div className="flex min-w-0 flex-1 flex-col overflow-y-auto p-6">
        <div className="mx-auto w-full max-w-4xl space-y-5">
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              Perplexity, Bits-Per-Byte & Zero-Shot Log-Likelihood MCQ Suite
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              Measures length-normalized log-likelihood accuracy across EN/KO benchmarks and checks
              for regressions between checkpoints.
            </p>
          </div>

          {singleReport && (
            <>
              <div className="grid grid-cols-4 gap-3">
                {[
                  {
                    label: "Perplexity",
                    value: singleReport.perplexity.toFixed(2),
                    sub: `loss=${singleReport.cross_entropy_loss.toFixed(4)}`,
                    cls: "text-cyan-300",
                  },
                  {
                    label: "Bits-Per-Byte",
                    value: `${singleReport.bits_per_byte.toFixed(3)}`,
                    sub: `${singleReport.eval_tokens} tok / ${singleReport.eval_bytes} B`,
                    cls: "text-violet-300",
                  },
                  {
                    label: "MCQ Accuracy",
                    value: `${(singleReport.mcq_accuracy * 100).toFixed(1)}%`,
                    sub: `${singleReport.mcq_correct} / ${singleReport.mcq_total} correct`,
                    cls: "text-emerald-300",
                  },
                  {
                    label: "Runtime",
                    value: `${singleReport.elapsed_sec}s`,
                    sub: singleReport.device,
                    cls: "text-slate-200",
                  },
                ].map((k) => (
                  <div
                    key={k.label}
                    className="rounded-xl border border-slate-800 bg-[#121722] p-3.5"
                  >
                    <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                      {k.label}
                    </div>
                    <div className={`mt-1 font-mono text-xl font-semibold tabular-nums ${k.cls}`}>
                      {k.value}
                    </div>
                    <div className="font-mono text-[10px] text-slate-500">{k.sub}</div>
                  </div>
                ))}
              </div>

              <div className="rounded-xl border border-slate-800 bg-[#121722] p-4">
                <div className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-300">
                  MCQ Benchmark Breakdown
                </div>
                <div className="divide-y divide-slate-800/80 font-mono text-xs">
                  {singleReport.mcq_results.map((item) => (
                    <div key={item.id} className="flex items-center justify-between py-2.5">
                      <div className="flex items-center gap-2">
                        {item.correct ? (
                          <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                        ) : (
                          <XCircle className="h-4 w-4 text-rose-400" />
                        )}
                        <span className="text-slate-200">{item.id}</span>
                      </div>
                      <div className="flex items-center gap-4 text-[11px]">
                        <span className="text-slate-400">
                          pred={item.predicted_idx} / gold={item.answer_idx}
                        </span>
                        <span className="text-slate-500">
                          scores=[{item.choice_scores.map((s) => s.toFixed(2)).join(", ")}]
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </>
          )}

          {diffReport && (
            <div className="space-y-4">
              <div
                className={`flex items-center gap-3 rounded-xl border p-4 ${
                  diffReport.regressed
                    ? "border-rose-500/40 bg-rose-500/10 text-rose-200"
                    : "border-emerald-500/40 bg-emerald-500/10 text-emerald-200"
                }`}
              >
                {diffReport.regressed ? (
                  <XCircle className="h-5 w-5 text-rose-400" />
                ) : (
                  <CheckCircle2 className="h-5 w-5 text-emerald-400" />
                )}
                <div className="text-sm font-semibold">
                  {diffReport.regressed
                    ? "REGRESSION DETECTED vs Base Checkpoint"
                    : "PASS — No Regression Detected"}
                </div>
              </div>

              <div className="grid grid-cols-3 gap-3">
                {[
                  {
                    label: "Perplexity",
                    vals: `${diffReport.base_perplexity.toFixed(2)} → ${diffReport.candidate_perplexity.toFixed(2)}`,
                    delta: `${diffReport.perplexity_delta >= 0 ? "+" : ""}${diffReport.perplexity_delta.toFixed(2)}`,
                    good: diffReport.perplexity_delta <= 0,
                  },
                  {
                    label: "Bits-Per-Byte",
                    vals: `${diffReport.base_bpb.toFixed(3)} → ${diffReport.candidate_bpb.toFixed(3)}`,
                    delta: `${diffReport.bpb_delta >= 0 ? "+" : ""}${diffReport.bpb_delta.toFixed(3)}`,
                    good: diffReport.bpb_delta <= 0,
                  },
                  {
                    label: "MCQ Accuracy",
                    vals: `${(diffReport.base_mcq_accuracy * 100).toFixed(0)}% → ${(diffReport.candidate_mcq_accuracy * 100).toFixed(0)}%`,
                    delta: `${diffReport.mcq_accuracy_delta >= 0 ? "+" : ""}${(diffReport.mcq_accuracy_delta * 100).toFixed(1)}%`,
                    good: diffReport.mcq_accuracy_delta >= 0,
                  },
                ].map((c) => (
                  <div
                    key={c.label}
                    className="rounded-xl border border-slate-800 bg-[#121722] p-4"
                  >
                    <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                      {c.label}
                    </div>
                    <div className="mt-1 font-mono text-base font-semibold text-slate-100 tabular-nums">
                      {c.vals}
                    </div>
                    <div
                      className={`mt-1 font-mono text-xs font-semibold ${
                        c.good ? "text-emerald-400" : "text-rose-400"
                      }`}
                    >
                      Δ {c.delta}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {!singleReport && !diffReport && (
            <div className="flex h-64 items-center justify-center rounded-xl border border-dashed border-slate-800 bg-[#121722]/50 text-xs text-slate-500">
              Select a checkpoint on the left and run the Evaluation Suite or Regression Diff.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
