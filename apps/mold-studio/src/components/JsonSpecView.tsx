import { useEffect, useState } from "react";
import { Check, RotateCcw, XCircle } from "lucide-react";
import type { ArchitectureSpec } from "../types";

interface JsonSpecViewProps {
  spec: ArchitectureSpec;
  onApply: (next: ArchitectureSpec) => void;
}

export function JsonSpecView({ spec, onApply }: JsonSpecViewProps) {
  const [text, setText] = useState(() => JSON.stringify(spec, null, 2));
  const [parseError, setParseError] = useState<string | null>(null);
  const [applied, setApplied] = useState(false);

  useEffect(() => {
    setText(JSON.stringify(spec, null, 2));
    setParseError(null);
  }, [spec]);

  const handleApply = () => {
    try {
      const parsed = JSON.parse(text) as ArchitectureSpec;
      if (!parsed.name || !Array.isArray(parsed.stages) || parsed.stages.length === 0) {
        throw new Error("ArchitectureSpec requires non-empty `name` and `stages`.");
      }
      setParseError(null);
      onApply(parsed);
      setApplied(true);
      setTimeout(() => setApplied(false), 1200);
    } catch (err) {
      setParseError(err instanceof Error ? err.message : String(err));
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
            onClick={handleApply}
            className="flex items-center gap-1 rounded-md bg-cyan-500 px-3 py-1 text-xs font-semibold text-slate-950 hover:bg-cyan-400"
          >
            <Check className="h-3.5 w-3.5" />
            {applied ? "Applied!" : "Apply JSON"}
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
