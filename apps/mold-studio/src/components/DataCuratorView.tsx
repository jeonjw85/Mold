import { useState } from "react";
import { Filter, Loader2, Play, ShieldAlert, Sparkles } from "lucide-react";
import { api } from "../api";
import type { CurateResponse } from "../types";

const SAMPLE_DIRTY_CORPUS = [
  "Transformers process token sequences via causal self-attention and RMSNorm layers.",
  "Contact alice@example.com or 010-1234-5678 from 192.168.0.1 about Korean LLM pretraining.",
  "short",
  "1234567890 !!! ??? ### @@@ 999888777666555",
  "spam footer\nspam footer\nspam footer\nspam footer\nspam footer",
  "Transformers process token sequences via causal self-attention and RMSNorm layers.",
  "Transformers process token sequences via causal self-attention and RMSNorm blocks.",
  "생성형 모델 사전학습 품질은 데이터 중복 제거와 품질 필터링에서 크게 좌우된다.",
  "Multi-Head Latent Attention compresses keys and values into a low-rank latent vector.",
].join("\n\n");

function highlightPiiTokens(text: string) {
  const parts = text.split(/(<EMAIL>|<PHONE>|<IP>|<RRN>)/g);
  return parts.map((part, i) =>
    /^<(EMAIL|PHONE|IP|RRN)>$/.test(part) ? (
      <span
        key={i}
        className="mx-0.5 rounded border border-amber-500/40 bg-amber-500/15 px-1 py-0.5 font-mono text-[10px] font-semibold text-amber-300"
      >
        {part}
      </span>
    ) : (
      <span key={i}>{part}</span>
    ),
  );
}

export function DataCuratorView() {
  const [rawText, setRawText] = useState(SAMPLE_DIRTY_CORPUS);
  const [minChars, setMinChars] = useState(25);
  const [minAlpha, setMinAlpha] = useState(0.45);
  const [maskPii, setMaskPii] = useState(true);
  const [exactDedup, setExactDedup] = useState(true);
  const [nearDedup, setNearDedup] = useState(true);
  const [threshold, setThreshold] = useState(0.8);

  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<CurateResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleRun = async () => {
    const docs = rawText
      .split("\n\n")
      .map((d) => d.trim())
      .filter(Boolean);
    if (docs.length === 0) return;

    setRunning(true);
    setError(null);
    try {
      const res = await api.curate({
        documents: docs,
        config: {
          min_chars: minChars,
          min_alpha_ratio: minAlpha,
          mask_pii: maskPii,
          exact_dedup: exactDedup,
          near_dedup: nearDedup,
          minhash_threshold: threshold,
        },
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  };

  const rep = result?.report ?? null;

  return (
    <div className="flex h-full min-h-0 flex-1 overflow-hidden bg-[#0b0e14]">
      {/* Left: Curator Rules */}
      <aside className="flex w-84 shrink-0 flex-col border-r border-slate-800 bg-[#0f131c]">
        <div className="flex items-center gap-2 border-b border-slate-800 px-4 py-3 text-xs font-semibold text-slate-200">
          <Filter className="h-4 w-4 text-cyan-400" />
          Data Curation Rules
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto p-4">
          <label className="block">
            <span className="mb-1 block text-[11px] text-slate-400">Min Characters</span>
            <input
              type="number"
              min={1}
              value={minChars}
              onChange={(e) => setMinChars(Math.max(1, Number(e.target.value) || 1))}
              className="w-full rounded-md border border-slate-800 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-slate-100"
            />
          </label>

          <label className="block">
            <div className="mb-1 flex justify-between text-[11px] text-slate-400">
              <span>Min Alpha/Hangul Ratio</span>
              <span className="font-mono text-slate-200">{(minAlpha * 100).toFixed(0)}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={0.95}
              step={0.05}
              value={minAlpha}
              onChange={(e) => setMinAlpha(Number(e.target.value))}
              className="w-full accent-cyan-400"
            />
          </label>

          <div className="space-y-2">
            {(
              [
                { label: "Mask PII (Email, Phone, IP, RRN)", checked: maskPii, set: setMaskPii },
                { label: "Exact SHA-256 Deduplication", checked: exactDedup, set: setExactDedup },
                { label: "MinHash LSH Near-Deduplication", checked: nearDedup, set: setNearDedup },
              ] as const
            ).map((t) => (
              <label
                key={t.label}
                className="flex cursor-pointer items-center justify-between rounded-md border border-slate-800 bg-slate-950/60 px-2.5 py-1.5"
              >
                <span className="text-xs text-slate-300">{t.label}</span>
                <input
                  type="checkbox"
                  checked={t.checked}
                  onChange={(e) => t.set(e.target.checked)}
                  className="h-3.5 w-3.5 accent-cyan-400"
                />
              </label>
            ))}
          </div>

          {nearDedup && (
            <label className="block">
              <div className="mb-1 flex justify-between text-[11px] text-slate-400">
                <span>MinHash Jaccard Threshold</span>
                <span className="font-mono text-slate-200">{threshold.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.5}
                max={0.98}
                step={0.02}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="w-full accent-violet-400"
              />
            </label>
          )}

          <button
            type="button"
            disabled={running}
            onClick={handleRun}
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-cyan-500 py-2 text-xs font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:opacity-50"
          >
            {running ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
            Run Data Curation
          </button>

          <button
            type="button"
            onClick={() => setRawText(SAMPLE_DIRTY_CORPUS)}
            className="flex w-full items-center justify-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 py-1.5 text-xs text-slate-300 hover:border-cyan-500/50 hover:text-cyan-300"
          >
            <Sparkles className="h-3.5 w-3.5 text-amber-400" />
            Load Dirty Sample Corpus
          </button>

          {error && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-2.5 font-mono text-xs text-rose-300">
              {error}
            </div>
          )}
        </div>
      </aside>

      {/* Right: Input Corpus + Funnel KPIs + Curated Output */}
      <div className="flex min-w-0 flex-1 flex-col overflow-y-auto p-6">
        <div className="mx-auto w-full max-w-4xl space-y-5">
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              Data Foundry — Quality Filter, PII Masking & MinHash LSH Dedup
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              Separate documents by blank lines (for large Parquet/PDF files use{" "}
              <code className="text-cyan-300">mold curate ./raw/*.parquet ./papers/*.pdf</code>).
            </p>
          </div>

          <textarea
            rows={7}
            value={rawText}
            onChange={(e) => setRawText(e.target.value)}
            className="w-full rounded-xl border border-slate-800 bg-[#121722] p-3.5 font-mono text-xs leading-relaxed text-slate-200 outline-none focus:border-cyan-500"
          />

          {rep && (
            <>
              <div className="grid grid-cols-4 gap-3">
                {[
                  {
                    label: "Kept / Input",
                    value: `${rep.kept_docs} / ${rep.input_docs}`,
                    sub: `${((rep.kept_docs / Math.max(1, rep.input_docs)) * 100).toFixed(0)}% retained`,
                    cls: "text-emerald-300",
                  },
                  {
                    label: "Quality / Len Drops",
                    value: `${rep.dropped_length + rep.dropped_quality}`,
                    sub: `len=${rep.dropped_length}, qual=${rep.dropped_quality}`,
                    cls: "text-rose-300",
                  },
                  {
                    label: "Dedup Drops",
                    value: `${rep.dropped_exact_dup + rep.dropped_near_dup}`,
                    sub: `exact=${rep.dropped_exact_dup}, minhash=${rep.dropped_near_dup}`,
                    cls: "text-violet-300",
                  },
                  {
                    label: "PII Redactions",
                    value: `${rep.pii_redactions}`,
                    sub: "email / phone / IP / RRN",
                    cls: "text-amber-300",
                  },
                ].map((c) => (
                  <div
                    key={c.label}
                    className="rounded-xl border border-slate-800 bg-[#121722] p-3.5"
                  >
                    <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                      {c.label}
                    </div>
                    <div className={`mt-1 font-mono text-xl font-semibold tabular-nums ${c.cls}`}>
                      {c.value}
                    </div>
                    <div className="font-mono text-[10px] text-slate-500">{c.sub}</div>
                  </div>
                ))}
              </div>

              <div className="space-y-2 rounded-xl border border-slate-800 bg-[#121722] p-4">
                <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
                  <ShieldAlert className="h-3.5 w-3.5 text-emerald-400" />
                  Cleaned & Deduplicated Documents ({result?.documents.length ?? 0})
                </div>
                <div className="space-y-2">
                  {result?.documents.map((doc, idx) => (
                    <div
                      key={idx}
                      className="rounded-lg border border-slate-800/90 bg-slate-950/60 p-3 font-mono text-xs leading-relaxed text-slate-200"
                    >
                      <span className="mr-2 text-slate-500">#{idx + 1}</span>
                      {highlightPiiTokens(doc)}
                    </div>
                  ))}
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
