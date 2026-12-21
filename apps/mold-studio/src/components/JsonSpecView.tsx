import { useEffect, useState } from "react";
import { Check, Loader2, RotateCcw, XCircle } from "lucide-react";
import { api } from "../api";
import { useI18n } from "../i18n";
import type { ArchitectureSpec } from "../types";

interface JsonSpecViewProps {
  spec: ArchitectureSpec;
  onApply: (next: ArchitectureSpec) => void;
}

export function JsonSpecView({ spec, onApply }: JsonSpecViewProps) {
  const { t } = useI18n();
  const [text, setText] = useState(() => JSON.stringify(spec, null, 2));
  const [parseError, setParseError] = useState<string | null>(null);
  const [validating, setValidating] = useState(false);
  const [applied, setApplied] = useState(false);

  useEffect(() => {
    setText(JSON.stringify(spec, null, 2));
    setParseError(null);
  }, [spec]);

  const handleApply = async () => {
    setValidating(true);
    try {
      const parsed: unknown = JSON.parse(text);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        throw new Error(t("ArchitectureSpec JSON must be an object."));
      }
      const validated = await api.validateSpec(parsed);
      setParseError(null);
      onApply(validated);
      setApplied(true);
      window.setTimeout(() => setApplied(false), 1200);
    } catch (err) {
      setParseError(err instanceof Error ? err.message : String(err));
    } finally {
      setValidating(false);
    }
  };

  return (
    <div className="flex h-full flex-col bg-[#10120f]">
      <div className="flex items-center justify-between border-b border-zinc-800 bg-[#181b17] px-4 py-2">
        <span className="font-mono text-xs text-zinc-300">
          {t("arch.json (2-way synced ArchitectureSpec IR)")}
        </span>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => {
              setText(JSON.stringify(spec, null, 2));
              setParseError(null);
            }}
            className="flex items-center gap-1 rounded-md border border-zinc-700 bg-zinc-800 px-2.5 py-1 text-xs text-zinc-300 hover:text-zinc-100"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            {t("Reset")}
          </button>
          <button
            type="button"
            disabled={validating}
            onClick={handleApply}
            className="flex items-center gap-1 rounded-md bg-[#bd8f3a] px-3 py-1 text-xs font-semibold text-zinc-950 hover:bg-[#d2a148] disabled:opacity-50"
          >
            {validating ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Check className="h-3.5 w-3.5" />
            )}
            {applied ? t("Applied!") : validating ? t("Validating…") : t("Apply JSON")}
          </button>
        </div>
      </div>

      {parseError && (
        <div className="flex items-center gap-2 border-b border-rose-500/30 bg-rose-500/10 px-4 py-2 font-mono text-xs text-rose-300">
          <XCircle className="h-4 w-4 shrink-0" />
          {parseError}
        </div>
      )}

      <textarea
        value={text}
        onChange={(e) => setText(e.target.value)}
        spellCheck={false}
        className="flex-1 resize-none bg-[#10120f] p-4 font-mono text-xs leading-5 text-zinc-200 outline-none"
      />
    </div>
  );
}
