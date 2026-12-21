import { useEffect, useRef, useState } from "react";
import { CheckCircle2, Loader2, Play, Scissors, Sparkles } from "lucide-react";
import { api } from "../api";
import { useI18n } from "../i18n";
import type { TokenizeInspection, TokenizerManifest } from "../types";

const PILL_COLORS = [
  "border-[#bd8f3a]/40 bg-[#bd8f3a]/15 text-[#e9d1a0]",
  "border-[#7d9180]/40 bg-[#7d9180]/15 text-[#c9d6c9]",
  "border-emerald-500/40 bg-emerald-500/15 text-emerald-200",
  "border-amber-500/40 bg-amber-500/15 text-amber-200",
  "border-sky-500/40 bg-sky-500/15 text-sky-200",
  "border-rose-500/40 bg-rose-500/15 text-rose-200",
];

const QUICK_SAMPLES = [
  {
    label: "English",
    text: "Multi-Head Latent Attention compresses keys and values into a low-rank latent vector.",
  },
  {
    label: "한국어",
    text: "생성형 언어 모델은 이전 토큰들의 문맥을 바탕으로 다음 토큰의 확률 분포를 예측한다.",
  },
  {
    label: "Python Code",
    text: "def rms_norm(x, weight, eps=1e-6):\n    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight",
  },
];

export function TokenizerLabView() {
  const { t } = useI18n();
  const [vocabSize, setVocabSize] = useState(1024);
  const [useSampleCorpus, setUseSampleCorpus] = useState(true);
  const [corpusText, setCorpusText] = useState("");
  const [training, setTraining] = useState(false);
  const [manifest, setManifest] = useState<TokenizerManifest | null>(null);

  const [inspectText, setInspectText] = useState(QUICK_SAMPLES[0].text);
  const [inspection, setInspection] = useState<TokenizeInspection | null>(null);
  const [inspecting, setInspecting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inspectSeqRef = useRef(0);
  const hasManifestRef = useRef(false);

  useEffect(() => {
    hasManifestRef.current = manifest !== null;
  }, [manifest]);

  useEffect(() => {
    api
      .tokenizerStatus()
      .then((res) => {
        if (res.manifest) setManifest(res.manifest);
      })
      .catch(() => {});
  }, []);

  const manifestSha = manifest?.sha256 ?? null;

  useEffect(() => {
    const seq = ++inspectSeqRef.current;
    const timer = window.setTimeout(async () => {
      if (!inspectText.trim()) {
        if (seq === inspectSeqRef.current) {
          setInspection(null);
          setInspecting(false);
        }
        return;
      }
      setInspecting(true);
      try {
        const res = await api.tokenizerInspect(inspectText);
        if (seq !== inspectSeqRef.current) return;
        setInspection(res);
        setError(null);
        // Sync manifest if first inspect triggered backend starter-tokenizer auto-training
        if (!hasManifestRef.current) {
          api
            .tokenizerStatus()
            .then((st) => {
              if (st.manifest) setManifest(st.manifest);
            })
            .catch(() => {});
        }
      } catch (err) {
        if (seq === inspectSeqRef.current) {
          setError(err instanceof Error ? err.message : String(err));
        }
      } finally {
        if (seq === inspectSeqRef.current) {
          setInspecting(false);
        }
      }
    }, 180);
    return () => window.clearTimeout(timer);
  }, [inspectText, manifestSha]);

  const handleTrain = async () => {
    setTraining(true);
    setError(null);
    try {
      const res = await api.tokenizerTrain({
        vocab_size: vocabSize,
        corpus_text: corpusText.trim() ? corpusText : null,
        use_sample_corpus: useSampleCorpus,
      });
      setManifest(res.manifest);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setTraining(false);
    }
  };

  return (
    <div className="flex h-full min-h-0 flex-1 overflow-hidden bg-[#10120f]">
      {/* Left: BPE Trainer */}
      <aside className="flex w-88 shrink-0 flex-col border-r border-zinc-800 bg-[#151814]">
        <div className="flex items-center gap-2 border-b border-zinc-800 px-4 py-3 text-xs font-semibold text-zinc-200">
          <Scissors className="h-4 w-4 text-[#d2a148]" />
          {t("Byte-Level BPE Trainer")}
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto p-4">
          <label className="block">
            <span className="mb-1.5 block text-xs text-zinc-400">{t("Target Vocab Size")}</span>
            <select
              value={vocabSize}
              onChange={(e) => setVocabSize(Number(e.target.value))}
              className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-100"
            >
              {[512, 1024, 2048, 4096, 8192, 16384].map((v) => (
                <option key={v} value={v}>
                  {t("{count} tokens", { count: v.toLocaleString() })}
                </option>
              ))}
            </select>
          </label>

          <label className="flex cursor-pointer items-center justify-between rounded-md border border-zinc-800 bg-zinc-950/60 px-3 py-2">
            <span className="text-xs text-zinc-300">{t("Include Built-in EN/KO/Code Corpus")}</span>
            <input
              type="checkbox"
              checked={useSampleCorpus}
              onChange={(e) => setUseSampleCorpus(e.target.checked)}
              className="h-3.5 w-3.5 accent-[#d2a148]"
            />
          </label>

          <label className="block">
            <span className="mb-1.5 block text-xs text-zinc-400">
              {t("Custom Corpus Text (optional, separated by blank lines)")}
            </span>
            <textarea
              rows={8}
              value={corpusText}
              onChange={(e) => setCorpusText(e.target.value)}
              placeholder={t("Paste domain text, Korean documents, or code snippets to train custom BPE merges…")}
              className="w-full resize-none rounded-md border border-zinc-800 bg-zinc-950 p-2.5 font-mono text-xs text-zinc-200 outline-none focus:border-[#bd8f3a]"
            />
          </label>

          <button
            type="button"
            disabled={training}
            onClick={handleTrain}
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-[#bd8f3a] py-2 text-xs font-semibold text-zinc-950 transition hover:bg-[#d2a148] disabled:opacity-50"
          >
            {training ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
            {training ? t("Training BPE Tokenizer…") : t("Train BPE Tokenizer")}
          </button>

          {manifest && (
            <div className="space-y-1.5 rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-3 font-mono text-[14px]">
              <div className="flex items-center gap-1.5 font-sans text-xs font-semibold text-emerald-300">
                <CheckCircle2 className="h-3.5 w-3.5" />
                {t("Active Tokenizer Ready")}
              </div>
              <div className="text-zinc-300">
                {t("Vocab: {actual} / {target}", { actual: manifest.actual_vocab_size.toLocaleString(), target: manifest.vocab_size.toLocaleString() })}
              </div>
              <div className="text-zinc-400">
                {t("Special:")} {manifest.special_tokens.join(" ")}
              </div>
              <div className="truncate text-[13px] text-zinc-500">
                SHA-256: {manifest.sha256.slice(0, 20)}…
              </div>
            </div>
          )}

          {error && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-2.5 font-mono text-xs text-rose-300">
              {error}
            </div>
          )}
        </div>
      </aside>

      {/* Right: Interactive Fertility & Token Boundary Inspector */}
      <div className="flex min-w-0 flex-1 flex-col overflow-y-auto p-6">
        <div className="mx-auto w-full max-w-4xl space-y-5">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-base font-semibold text-zinc-100">
                {t("Token Boundary & Fertility Inspector")}
              </h2>
              <p className="mt-0.5 text-xs text-zinc-400">
                {t("Measure subword fragmentation, Korean/English compression ratio (bytes/token), and exact token boundaries in real time.")}
              </p>
            </div>
            <div className="flex shrink-0 items-center gap-1.5">
              {QUICK_SAMPLES.map((s) => (
                <button
                  key={s.label}
                  type="button"
                  onClick={() => setInspectText(s.text)}
                  className="flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-xs text-zinc-300 hover:border-[#bd8f3a]/60 hover:text-[#dfb86c]"
                >
                  <Sparkles className="h-3 w-3 text-[#d2a148]" />
                  {t(s.label)}
                </button>
              ))}
            </div>
          </div>

          <textarea
            rows={4}
            value={inspectText}
            onChange={(e) => setInspectText(e.target.value)}
            placeholder={t("Type text to inspect tokenization…")}
            className="w-full rounded-xl border border-zinc-800 bg-[#1a1d19] p-3.5 font-mono text-xs leading-relaxed text-zinc-100 outline-none focus:border-[#bd8f3a]"
          />

          {/* KPI Strip */}
          <div className="grid grid-cols-4 gap-3">
            {[
              {
                label: t("Token Count"),
                value: inspection ? `${inspection.token_count}` : "-",
                sub: inspection ? `${inspection.char_count} chars · ${inspection.byte_count} B` : "",
              },
              {
                label: t("Fertility"),
                value: inspection ? `${inspection.fertility.toFixed(2)}` : "-",
                sub: t("tokens / whitespace word"),
              },
              {
                label: t("Byte Compression"),
                value: inspection ? `${inspection.bytes_per_token.toFixed(2)}` : "-",
                sub: t("UTF-8 bytes / token"),
              },
              {
                label: t("Char Compression"),
                value: inspection ? `${inspection.chars_per_token.toFixed(2)}` : "-",
                sub: t("characters / token"),
              },
            ].map((card) => (
              <div
                key={card.label}
                className="rounded-xl border border-zinc-800 bg-[#1a1d19] p-3.5"
              >
                <div className="text-[13px] font-semibold text-zinc-400">
                  {card.label}
                </div>
                <div className="mt-1 font-mono text-xl font-semibold text-[#dfb86c] tabular-nums">
                  {card.value}
                </div>
                <div className="mt-0.5 font-mono text-[13px] text-zinc-500">{card.sub}</div>
              </div>
            ))}
          </div>

          {/* Color-coded Token Pills */}
          <div className="rounded-xl border border-zinc-800 bg-[#1a1d19] p-4">
            <div className="mb-3 flex items-center justify-between">
              <span className="text-xs font-semibold text-zinc-300">
                {t("Tokenized Pieces")}
              </span>
              {inspecting && <Loader2 className="h-3.5 w-3.5 animate-spin text-[#d2a148]" />}
            </div>

            {inspection ? (
              <div className="flex flex-wrap gap-1.5">
                {inspection.pieces.map((piece, idx) => (
                  <span
                    key={`${piece.id}-${idx}`}
                    title={`id=${piece.id} | raw=${piece.raw_token} | ${piece.byte_len} bytes`}
                    className={`rounded border px-1.5 py-0.5 font-mono text-xs whitespace-pre ${
                      PILL_COLORS[idx % PILL_COLORS.length]
                    }`}
                  >
                    {piece.text === "\n" ? "↵" : piece.text}
                  </span>
                ))}
              </div>
            ) : (
              <div className="text-xs text-zinc-500">{t("Enter text above to inspect tokens.")}</div>
            )}
          </div>

          {/* Raw Token IDs */}
          {inspection && (
            <div className="rounded-xl border border-zinc-800 bg-[#1a1d19] p-4">
              <div className="mb-2 text-xs font-semibold text-zinc-300">
                {t("Token IDs")}
              </div>
              <div className="font-mono text-xs leading-relaxed text-zinc-400">
                [{inspection.pieces.map((p) => p.id).join(", ")}]
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
