import { CheckCircle2 } from "lucide-react";

export function Toast({ title, detail }: { title: string; detail?: string }) {
  return (
    <div
      role="status"
      aria-live="polite"
      className="fixed right-4 top-16 z-50 flex max-w-md items-start gap-2.5 rounded-md border border-emerald-500/40 bg-[#1a1d19] px-3.5 py-2.5 text-xs text-emerald-100 shadow-lg"
    >
      <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
      <div className="min-w-0">
        <div className="font-medium text-emerald-200">{title}</div>
        {detail && <div className="mt-0.5 break-all text-zinc-400">{detail}</div>}
      </div>
    </div>
  );
}
