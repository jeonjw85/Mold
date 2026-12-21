import { useCallback, useEffect, useState } from "react";
import {
  ArrowRight,
  CheckCircle2,
  Database,
  DownloadCloud,
  Filter,
  Loader2,
  Play,
  RefreshCw,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import { api } from "../api";
import { useI18n } from "../i18n";
import { fmtNum } from "../format";
import type {
  CollectResult,
  CollectSource,
  CollectedDatasetInfo,
  CurateResponse,
  HfDatasetPreset,
} from "../types";

interface DataCuratorViewProps {
  onUseDatasetForTrain: (datasetPath: string) => void;
}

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
        className="mx-0.5 rounded border border-amber-500/40 bg-amber-500/15 px-1 py-0.5 font-mono text-[13px] font-semibold text-amber-300"
      >
        {part}
      </span>
    ) : (
      <span key={i}>{part}</span>
    ),
  );
}

export function DataCuratorView({ onUseDatasetForTrain }: DataCuratorViewProps) {
  const { t } = useI18n();
  const [mode, setMode] = useState<"collect" | "curate">("collect");

  // Auto-Collector state
  const [hfPresets, setHfPresets] = useState<HfDatasetPreset[]>([]);
  const [savedDatasets, setSavedDatasets] = useState<CollectedDatasetInfo[]>([]);
  const [source, setSource] = useState<CollectSource>("hf_dataset");
  const [datasetName, setDatasetName] = useState("tinystories-sample");
  const [hfPreset, setHfPreset] = useState("tinystories");
  const [hfRepoId, setHfRepoId] = useState("");
  const [wikiLang, setWikiLang] = useState("ko");
  const [wikiQuery, setWikiQuery] = useState("인공지능");
  const [arxivQuery, setArxivQuery] = useState("cat:cs.CL");
  const [gitTarget, setGitTarget] = useState("");
  const [urlLines, setUrlLines] = useState("");
  const [respectRobots, setRespectRobots] = useState(true);
  const [maxDocs, setMaxDocs] = useState(30);
  const [maxMb, setMaxMb] = useState(200);
  const [autoCurate, setAutoCurate] = useState(true);
  const [collecting, setCollecting] = useState(false);
  const [collectResult, setCollectResult] = useState<CollectResult | null>(null);

  // Manual Curator state
  const [rawText, setRawText] = useState(SAMPLE_DIRTY_CORPUS);
  const [minChars, setMinChars] = useState(25);
  const [minAlpha, setMinAlpha] = useState(0.45);
  const [maskPii, setMaskPii] = useState(true);
  const [exactDedup, setExactDedup] = useState(true);
  const [nearDedup, setNearDedup] = useState(true);
  const [threshold, setThreshold] = useState(0.8);
  const [runningCurate, setRunningCurate] = useState(false);
  const [curateResult, setCurateResult] = useState<CurateResponse | null>(null);

  const [error, setError] = useState<string | null>(null);

  const refreshDatasets = useCallback(async () => {
    try {
      const list = await api.listDatasets();
      setSavedDatasets(list);
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    api
      .collectPresets()
      .then(setHfPresets)
      .catch(() => {});
    refreshDatasets();
  }, [refreshDatasets]);

  const handleCollect = async () => {
    setCollecting(true);
    setError(null);
    try {
      const res = await api.collectRun({
        source,
        name: datasetName.trim() || `${source}-corpus`,
        hf_preset: source === "hf_dataset" && !hfRepoId.trim() ? hfPreset : null,
        hf_repo_id: source === "hf_dataset" && hfRepoId.trim() ? hfRepoId.trim() : null,
        wiki_lang: wikiLang,
        wiki_query: wikiQuery.trim() || null,
        arxiv_query: arxivQuery.trim() || "cat:cs.CL",
        git_target: gitTarget.trim() || null,
        urls: urlLines
          .split("\n")
          .map((u) => u.trim())
          .filter(Boolean),
        respect_robots: respectRobots,
        max_docs: maxDocs,
        max_mb: maxMb,
        run_curator: autoCurate,
      });
      setCollectResult(res);
      await refreshDatasets();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setCollecting(false);
    }
  };

  const handleManualCurate = async () => {
    const docs = rawText
      .split("\n\n")
      .map((d) => d.trim())
      .filter(Boolean);
    if (docs.length === 0) return;
    setRunningCurate(true);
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
      setCurateResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunningCurate(false);
    }
  };

  const rep = curateResult?.report ?? null;

  return (
    <div className="flex h-full min-h-0 flex-1 overflow-hidden bg-[#10120f]">
      {/* Left Sidebar: Mode Switcher + Config */}
      <aside className="flex w-88 shrink-0 flex-col border-r border-zinc-800 bg-[#151814]">
        <div className="flex items-center justify-between border-b border-zinc-800 px-3.5 py-2.5">
          <div className="grid w-full grid-cols-2 gap-1 rounded-md border border-zinc-800 bg-zinc-950 p-0.5">
            <button
              type="button"
              onClick={() => setMode("collect")}
              className={`flex items-center justify-center gap-1.5 rounded py-1 text-xs font-medium transition ${
                mode === "collect"
                  ? "bg-zinc-800 text-[#dfb86c]"
                  : "text-zinc-400 hover:text-zinc-200"
              }`}
            >
              <DownloadCloud className="h-3.5 w-3.5" />
              {t("Auto-Collect")}
            </button>
            <button
              type="button"
              onClick={() => setMode("curate")}
              className={`flex items-center justify-center gap-1.5 rounded py-1 text-xs font-medium transition ${
                mode === "curate"
                  ? "bg-zinc-800 text-[#dfb86c]"
                  : "text-zinc-400 hover:text-zinc-200"
              }`}
            >
              <Filter className="h-3.5 w-3.5" />
              {t("Manual Curate")}
            </button>
          </div>
        </div>

        <div className="flex-1 space-y-3.5 overflow-y-auto p-4">
          {mode === "collect" ? (
            <>
              <div>
                <span className="mb-1.5 block text-[14px] text-zinc-400">{t("Source Pipeline")}</span>
                <div className="grid grid-cols-3 gap-1">
                  {(
                    [
                      { id: "hf_dataset", label: "HF Hub" },
                      { id: "wikipedia", label: "Wikipedia" },
                      { id: "arxiv", label: "arXiv" },
                      { id: "git_repo", label: t("Git Code") },
                      { id: "urls", label: t("Web URLs") },
                    ] as const
                  ).map((s) => (
                    <button
                      key={s.id}
                      type="button"
                      onClick={() => {
                        setSource(s.id);
                        setDatasetName(
                          s.id === "hf_dataset"
                            ? `${hfPreset}-sample`
                            : s.id === "wikipedia"
                              ? `wiki-${wikiLang}`
                              : `${s.id}-corpus`,
                        );
                      }}
                      className={`rounded border py-1 font-mono text-[13px] transition ${
                        source === s.id
                          ? "border-[#d2a148]/70 bg-[#bd8f3a]/15 text-[#e9d1a0]"
                          : "border-zinc-800 bg-zinc-950 text-zinc-400 hover:text-zinc-200"
                      }`}
                    >
                      {s.label}
                    </button>
                  ))}
                </div>
              </div>

              <label className="block">
                <span className="mb-1 block text-[14px] text-zinc-400">{t("Dataset Name")}</span>
                <input
                  type="text"
                  value={datasetName}
                  onChange={(e) => setDatasetName(e.target.value)}
                  className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100 outline-none focus:border-[#bd8f3a]"
                />
              </label>

              {source === "hf_dataset" && (
                <>
                  <label className="block">
                    <span className="mb-1 block text-[14px] text-zinc-400">
                      {t("Curated Open Dataset Preset")}
                    </span>
                    <select
                      value={hfPreset}
                      onChange={(e) => {
                        setHfPreset(e.target.value);
                        setHfRepoId("");
                        setDatasetName(`${e.target.value}-sample`);
                      }}
                      className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-2 py-1.5 text-xs text-zinc-100"
                    >
                      {hfPresets.map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.label}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="block">
                    <span className="mb-1 block text-[14px] text-zinc-400">
                      {t("Or Custom HF Dataset Repo ID")}
                    </span>
                    <input
                      type="text"
                      value={hfRepoId}
                      onChange={(e) => setHfRepoId(e.target.value)}
                      placeholder={t("e.g. roneneldan/TinyStories")}
                      className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100 outline-none focus:border-[#bd8f3a]"
                    />
                  </label>
                </>
              )}

              {source === "wikipedia" && (
                <div className="grid grid-cols-3 gap-2">
                  <label className="block">
                    <span className="mb-1 block text-[14px] text-zinc-400">{t("Lang")}</span>
                    <select
                      value={wikiLang}
                      onChange={(e) => setWikiLang(e.target.value)}
                      className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-2 py-1.5 font-mono text-xs text-zinc-100"
                    >
                      <option value="ko">ko</option>
                      <option value="en">en</option>
                      <option value="ja">ja</option>
                    </select>
                  </label>
                  <label className="col-span-2 block">
                    <span className="mb-1 block text-[14px] text-zinc-400">
                      {t("Topic Query (blank=random)")}
                    </span>
                    <input
                      type="text"
                      value={wikiQuery}
                      onChange={(e) => setWikiQuery(e.target.value)}
                      className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100 outline-none focus:border-[#bd8f3a]"
                    />
                  </label>
                </div>
              )}

              {source === "arxiv" && (
                <label className="block">
                  <span className="mb-1 block text-[14px] text-zinc-400">arXiv Query</span>
                  <input
                    type="text"
                    value={arxivQuery}
                    onChange={(e) => setArxivQuery(e.target.value)}
                    placeholder={t("cat:cs.CL OR cat:cs.LG")}
                    className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100 outline-none focus:border-[#bd8f3a]"
                  />
                </label>
              )}

              {source === "git_repo" && (
                <label className="block">
                  <span className="mb-1 block text-[14px] text-zinc-400">
                    {t("Local Path or Public Git URL")}
                  </span>
                  <input
                    type="text"
                    value={gitTarget}
                    onChange={(e) => setGitTarget(e.target.value)}
                    placeholder="/path/to/repo or https://github.com/..."
                    className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100 outline-none focus:border-[#bd8f3a]"
                  />
                </label>
              )}

              {source === "urls" && (
                <>
                  <label className="block">
                    <span className="mb-1 block text-[14px] text-zinc-400">
                      {t("Public URLs (one per line)")}
                    </span>
                    <textarea
                      rows={4}
                      value={urlLines}
                      onChange={(e) => setUrlLines(e.target.value)}
                      placeholder="https://docs.python.org/3/tutorial/"
                      className="w-full resize-none rounded-md border border-zinc-800 bg-zinc-950 p-2 font-mono text-xs text-zinc-100 outline-none focus:border-[#bd8f3a]"
                    />
                  </label>
                  <label className="flex cursor-pointer items-center justify-between rounded-md border border-zinc-800 bg-zinc-950/60 px-2.5 py-1.5">
                    <span className="text-xs text-zinc-300">{t("Strictly Respect robots.txt")}</span>
                    <input
                      type="checkbox"
                      checked={respectRobots}
                      onChange={(e) => setRespectRobots(e.target.checked)}
                      className="h-3.5 w-3.5 accent-[#d2a148]"
                    />
                  </label>
                </>
              )}

              <div className="grid grid-cols-2 gap-2">
                <label className="block">
                  <span className="mb-1 block text-[14px] text-zinc-400">{t("Max Documents")}</span>
                  <input
                    type="number"
                    min={1}
                    max={5000}
                    value={maxDocs}
                    onChange={(e) => setMaxDocs(Math.max(1, Number(e.target.value) || 20))}
                    className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100"
                  />
                </label>
                <label className="block">
                  <span className="mb-1 block text-[14px] text-zinc-400">{t("Max Total Size (MB)")}</span>
                  <input
                    type="number"
                    min={1}
                    max={2048}
                    value={maxMb}
                    onChange={(e) =>
                      setMaxMb(Math.min(2048, Math.max(1, Number(e.target.value) || 200)))
                    }
                    className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100"
                  />
                </label>
              </div>

              <label className="flex cursor-pointer items-center justify-between rounded-md border border-zinc-800 bg-zinc-950/60 px-2.5 py-1.5">
                <span className="text-xs text-zinc-300">{t("Auto-Curate (Filter + PII + MinHash)")}</span>
                <input
                  type="checkbox"
                  checked={autoCurate}
                  onChange={(e) => setAutoCurate(e.target.checked)}
                  className="h-3.5 w-3.5 accent-[#d2a148]"
                />
              </label>

              <button
                type="button"
                disabled={collecting}
                onClick={handleCollect}
                className="flex w-full items-center justify-center gap-2 rounded-lg bg-[#bd8f3a] py-2 text-xs font-semibold text-zinc-950 transition hover:bg-[#d2a148] disabled:opacity-50"
              >
                {collecting ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <DownloadCloud className="h-4 w-4" />
                )}
                {collecting ? t("Collecting & Curating…") : t("Collect & Save Dataset")}
              </button>
            </>
          ) : (
            <>
              <label className="block">
                <span className="mb-1 block text-[14px] text-zinc-400">{t("Min Characters")}</span>
                <input
                  type="number"
                  min={1}
                  value={minChars}
                  onChange={(e) => setMinChars(Math.max(1, Number(e.target.value) || 1))}
                  className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100"
                />
              </label>

              <label className="block">
                <div className="mb-1 flex justify-between text-[14px] text-zinc-400">
                  <span>{t("Min Alpha/Hangul Ratio")}</span>
                  <span className="font-mono text-zinc-200">{(minAlpha * 100).toFixed(0)}%</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={0.95}
                  step={0.05}
                  value={minAlpha}
                  onChange={(e) => setMinAlpha(Number(e.target.value))}
                  className="w-full accent-[#d2a148]"
                />
              </label>

              <div className="space-y-2">
                {(
                  [
                    { label: t("Mask PII (Email, Phone, IP, RRN)"), checked: maskPii, set: setMaskPii },
                    { label: t("Exact SHA-256 Dedup"), checked: exactDedup, set: setExactDedup },
                    { label: t("MinHash LSH Near-Dedup"), checked: nearDedup, set: setNearDedup },
                  ] as const
                ).map((t) => (
                  <label
                    key={t.label}
                    className="flex cursor-pointer items-center justify-between rounded-md border border-zinc-800 bg-zinc-950/60 px-2.5 py-1.5"
                  >
                    <span className="text-xs text-zinc-300">{t.label}</span>
                    <input
                      type="checkbox"
                      checked={t.checked}
                      onChange={(e) => t.set(e.target.checked)}
                      className="h-3.5 w-3.5 accent-[#d2a148]"
                    />
                  </label>
                ))}
              </div>

              {nearDedup && (
                <label className="block">
                  <div className="mb-1 flex justify-between text-[14px] text-zinc-400">
                    <span>{t("MinHash Jaccard Threshold")}</span>
                    <span className="font-mono text-zinc-200">{threshold.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.5}
                    max={0.98}
                    step={0.02}
                    value={threshold}
                    onChange={(e) => setThreshold(Number(e.target.value))}
                    className="w-full accent-[#9aae9c]"
                  />
                </label>
              )}

              <button
                type="button"
                disabled={runningCurate}
                onClick={handleManualCurate}
                className="flex w-full items-center justify-center gap-2 rounded-lg bg-[#bd8f3a] py-2 text-xs font-semibold text-zinc-950 transition hover:bg-[#d2a148] disabled:opacity-50"
              >
                {runningCurate ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Play className="h-4 w-4" />
                )}
                {t("Run Data Curation")}
              </button>

              <button
                type="button"
                onClick={() => setRawText(SAMPLE_DIRTY_CORPUS)}
                className="flex w-full items-center justify-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 py-1.5 text-xs text-zinc-300 hover:border-[#bd8f3a]/50 hover:text-[#dfb86c]"
              >
                <Sparkles className="h-3.5 w-3.5 text-amber-400" />
                {t("Load Dirty Sample Corpus")}
              </button>
            </>
          )}

          {error && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-2.5 font-mono text-xs text-rose-300">
              {error}
            </div>
          )}
        </div>
      </aside>

      {/* Right Main Area */}
      <div className="flex min-w-0 flex-1 flex-col overflow-y-auto p-6">
        <div className="mx-auto w-full max-w-4xl space-y-5">
          {mode === "collect" ? (
            <>
              <div>
                <h2 className="text-base font-semibold text-zinc-100">
                  {t("Automated Data Collector · HF Datasets · Wikipedia · arXiv · Git · Web")}
                </h2>
                <p className="mt-0.5 text-xs text-zinc-400">
                  {t("Automatically acquire open corpora, filter quality & redact PII/duplicates, and send the saved dataset directly to Pretrain.")}
                </p>
              </div>

              {collectResult && (
                <div className="space-y-4">
                  <div className="flex items-center justify-between rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-4">
                    <div className="flex items-center gap-2.5">
                      <CheckCircle2 className="h-5 w-5 text-emerald-400" />
                      <div>
                        <div className="text-sm font-semibold text-emerald-200">
                          {t("Collected '{name}' ({sec}s)", { name: collectResult.dataset_name, sec: collectResult.elapsed_sec })}
                        </div>
                        <div className="font-mono text-[14px] text-zinc-300">
                          {t("{raw} raw → {kept} kept · {chars} chars", { raw: collectResult.raw_docs, kept: collectResult.kept_docs, chars: fmtNum(collectResult.total_chars, 1) })}
                        </div>
                      </div>
                    </div>
                    {collectResult.dataset_path && (
                      <button
                        type="button"
                        onClick={() => onUseDatasetForTrain(collectResult.dataset_path as string)}
                        className="flex items-center gap-1.5 rounded-lg bg-emerald-500 px-3 py-1.5 text-xs font-semibold text-zinc-950 hover:bg-emerald-400"
                      >
                        {t("Train on This Dataset")}
                        <ArrowRight className="h-3.5 w-3.5" />
                      </button>
                    )}
                  </div>

                  {collectResult.preview_docs.length > 0 && (
                    <div className="space-y-2 rounded-xl border border-zinc-800 bg-[#1a1d19] p-4">
                      <div className="text-xs font-semibold text-zinc-300">
                        {t("Collected Sample Previews")}
                      </div>
                      <div className="space-y-2">
                        {collectResult.preview_docs.map((doc, idx) => (
                          <div
                            key={idx}
                            className="rounded-lg border border-zinc-800/90 bg-zinc-950/60 p-3 font-mono text-xs leading-relaxed text-zinc-300"
                          >
                            <span className="mr-2 text-zinc-500">#{idx + 1}</span>
                            {highlightPiiTokens(doc)}
                            {doc.length >= 400 ? "…" : ""}
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Saved Datasets Library */}
              <div className="rounded-xl border border-zinc-800 bg-[#1a1d19] p-4">
                <div className="mb-3 flex items-center justify-between">
                  <span className="flex items-center gap-2 text-xs font-semibold text-zinc-300">
                    <Database className="h-3.5 w-3.5 text-[#d2a148]" />
                    {t("Saved Local Datasets ({count})", { count: savedDatasets.length })}
                  </span>
                  <button
                    type="button"
                    onClick={refreshDatasets}
                    className="rounded p-1 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                  </button>
                </div>

                {savedDatasets.length === 0 ? (
                  <div className="text-xs text-zinc-500">
                    {t("No collected datasets yet. Pick a source on the left (e.g. TinyStories, Korean Wikipedia, arXiv, or a Git repo) and click Collect & Save Dataset.")}
                  </div>
                ) : (
                  <div className="divide-y divide-zinc-800/80">
                    {savedDatasets.map((ds) => (
                      <div key={ds.path} className="flex items-center justify-between py-2.5">
                        <div className="min-w-0">
                          <div className="flex items-center gap-2">
                            <span className="font-mono text-xs font-semibold text-zinc-100">
                              {ds.name}
                            </span>
                            <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[13px] text-[#dfb86c]">
                              {ds.source}
                            </span>
                          </div>
                          <div className="mt-0.5 font-mono text-[13px] text-zinc-400">
                            {ds.num_docs.toLocaleString()} docs · {fmtNum(ds.total_chars, 1)} chars
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => onUseDatasetForTrain(ds.path)}
                          className="flex shrink-0 items-center gap-1 rounded-md border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-xs text-zinc-200 hover:border-[#bd8f3a]/60 hover:text-[#dfb86c]"
                        >
                          {t("Use in Pretrain")}
                          <ArrowRight className="h-3 w-3" />
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </>
          ) : (
            <>
              <div>
                <h2 className="text-base font-semibold text-zinc-100">
                  {t("Manual Curation Sandbox: Quality Filter, PII Masking & MinHash LSH")}
                </h2>
                <p className="mt-0.5 text-xs text-zinc-400">
                  {t("Test curation heuristics directly on raw text blocks separated by blank lines.")}
                </p>
              </div>

              <textarea
                rows={7}
                value={rawText}
                onChange={(e) => setRawText(e.target.value)}
                className="w-full rounded-xl border border-zinc-800 bg-[#1a1d19] p-3.5 font-mono text-xs leading-relaxed text-zinc-200 outline-none focus:border-[#bd8f3a]"
              />

              {rep && (
                <>
                  <div className="grid grid-cols-4 gap-3">
                    {[
                      {
                        label: t("Kept / Input"),
                        value: `${rep.kept_docs} / ${rep.input_docs}`,
                        sub: t("{pct}% retained", { pct: ((rep.kept_docs / Math.max(1, rep.input_docs)) * 100).toFixed(0) }),
                        cls: "text-emerald-300",
                      },
                      {
                        label: t("Quality / Len Drops"),
                        value: `${rep.dropped_length + rep.dropped_quality}`,
                        sub: t("len={len}, qual={qual}", { len: rep.dropped_length, qual: rep.dropped_quality }),
                        cls: "text-rose-300",
                      },
                      {
                        label: t("Dedup Drops"),
                        value: `${rep.dropped_exact_dup + rep.dropped_near_dup}`,
                        sub: t("exact={exact}, minhash={minhash}", { exact: rep.dropped_exact_dup, minhash: rep.dropped_near_dup }),
                        cls: "text-[#b8c7b9]",
                      },
                      {
                        label: t("PII Redactions"),
                        value: `${rep.pii_redactions}`,
                        sub: t("email / phone / IP / RRN"),
                        cls: "text-amber-300",
                      },
                    ].map((c) => (
                      <div
                        key={c.label}
                        className="rounded-xl border border-zinc-800 bg-[#1a1d19] p-3.5"
                      >
                        <div className="text-[13px] font-semibold text-zinc-400">
                          {c.label}
                        </div>
                        <div className={`mt-1 font-mono text-xl font-semibold tabular-nums ${c.cls}`}>
                          {c.value}
                        </div>
                        <div className="font-mono text-[13px] text-zinc-500">{c.sub}</div>
                      </div>
                    ))}
                  </div>

                  <div className="space-y-2 rounded-xl border border-zinc-800 bg-[#1a1d19] p-4">
                    <div className="flex items-center gap-2 text-xs font-semibold text-zinc-300">
                      <ShieldAlert className="h-3.5 w-3.5 text-emerald-400" />
                      {t("Cleaned & Deduplicated Documents ({count})", { count: curateResult?.documents.length ?? 0 })}
                    </div>
                    <div className="space-y-2">
                      {curateResult?.documents.map((doc, idx) => (
                        <div
                          key={idx}
                          className="rounded-lg border border-zinc-800/90 bg-zinc-950/60 p-3 font-mono text-xs leading-relaxed text-zinc-200"
                        >
                          <span className="mr-2 text-zinc-500">#{idx + 1}</span>
                          {highlightPiiTokens(doc)}
                        </div>
                      ))}
                    </div>
                  </div>
                </>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
