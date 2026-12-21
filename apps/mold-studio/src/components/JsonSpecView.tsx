import { useEffect, useState } from "react";
import { Check, Loader2, RotateCcw, XCircle } from "lucide-react";
import { api } from "../api";
import type { ArchitectureSpec } from "../types";

interface JsonSpecViewProps {
  spec: ArchitectureSpec;
  onApply: (next: ArchitectureSpec) => void;
}

export function JsonSpecView({ spec, onApply }: JsonSpecViewProps) {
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
        throw new Error("ArchitectureSpec JSON must be an object.");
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
    <div className="flex h-full flex-col bg-[#0b0e14]">
      <div className="flex items-center justify-between border-b border-slate-800 bg-[#10141e] px-4 py-2">
        <span className="font-mono text-xs text-slate-300">
          arch.json (2-way synced ArchitectureSpec IR)
        </span>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => {
              setText(JSON.stringify(spec, null, 2));
              setParseError(null);
            }}
            className="flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs text-slate-300 hover:text-slate-100"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset
          </button>
          <button
            type="button"
            disabled={validating}
            onClick={handleApply}
            className="flex items-center gap-1 rounded-md bg-cyan-500 px-3 py-1 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
          >
            {validating ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Check className="h-3.5 w-3.5" />
            )}
            {applied ? "Applied!" : validating ? "Validating…" : "Apply JSON"}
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
        className="flex-1 resize-none bg-[#0b0e14] p-4 font-mono text-xs leading-5 text-slate-200 outline-none"
      />
    </div>
  );
}
