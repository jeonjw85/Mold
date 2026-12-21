import { useState } from "react";
import { Check, CheckCircle2, Copy, Cpu, Download, Loader2, XCircle } from "lucide-react";
import type { CodegenResponse, MetaVerifyResponse } from "../types";
import { useI18n } from "../i18n";
import { Toast } from "./Toast";

interface CodeViewProps {
  codegen: CodegenResponse | null;
  loading: boolean;
  torchAvailable: boolean;
  verifyingMeta: boolean;
  metaResult: MetaVerifyResponse | null;
  onVerifyMeta: () => void;
  modelName: string;
}

type CodeFileTab = "model_py" | "config_json" | "verify_py";

const PY_KEYWORDS = new Set([
    "from", "import", "as", "class", "def", "return", "if", "elif", "else",
    "for", "in", "with", "assert", "raise", "and", "or", "not", "None", "True", "False", "self",
]);

function highlightPythonLine(line: string) {
  const commentIdx = line.indexOf("#");
  const codePart = commentIdx >= 0 ? line.slice(0, commentIdx) : line;
  const commentPart = commentIdx >= 0 ? line.slice(commentIdx) : "";

  const tokens = codePart.split(/(\b[A-Za-z_][A-Za-z0-9_]*\b|"[^"]*"|'[^']*')/g);
  return (
    <>
      {tokens.map((tok, i) => {
        if (!tok) return null;
        if (tok.startsWith('"') || tok.startsWith("'")) {
          return (
            <span key={i} className="text-emerald-300">
              {tok}
            </span>
          );
        }
        if (PY_KEYWORDS.has(tok)) {
          return (
            <span key={i} className="text-[#b8c7b9]">
              {tok}
            </span>
          );
        }
        if (/^[A-Z][A-Za-z0-9_]*$/.test(tok)) {
          return (
            <span key={i} className="text-[#a8cbe6]">
              {tok}
            </span>
          );
        }
        return <span key={i}>{tok}</span>;
      })}
      {commentPart && <span className="text-zinc-500">{commentPart}</span>}
    </>
  );
}

export function CodeView({
  codegen,
  loading,
  torchAvailable,
  verifyingMeta,
  metaResult,
  onVerifyMeta,
  modelName,
}: CodeViewProps) {
  const { t } = useI18n();
  const [fileTab, setFileTab] = useState<CodeFileTab>("model_py");
  const [copied, setCopied] = useState(false);
  const [downloadNotice, setDownloadNotice] = useState<string | null>(null);

  const fileMap: Record<CodeFileTab, { filename: string; content: string | null }> = {
    model_py: { filename: "model.py", content: codegen?.model_py ?? null },
    config_json: { filename: "config.json", content: codegen?.config_json ?? null },
    verify_py: { filename: "verify.py", content: codegen?.verify_py ?? null },
  };

  const activeFile = fileMap[fileTab];
  const content = activeFile.content ?? "";

  const handleCopy = async () => {
    if (!content) return;
    try {
      await navigator.clipboard.writeText(content);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // Fallback for non-HTTPS or WebView contexts where clipboard API is restricted
      try {
        const ta = document.createElement("textarea");
        ta.value = content;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
        setCopied(true);
        window.setTimeout(() => setCopied(false), 1500);
      } catch {
        // Ignore if copy is completely blocked by host policy
      }
    }
  };

  const handleDownload = () => {
    if (!content) return;
    const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    const fileName = `${modelName}_${activeFile.filename}`;
    a.download = fileName;
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    setDownloadNotice(fileName);
    window.setTimeout(
      () => setDownloadNotice((current) => (current === fileName ? null : current)),
      4000,
    );
  };

  return (
    <div className="flex h-full min-w-0 flex-col overflow-hidden bg-[#10120f]">
      {/* Toolbar */}
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-zinc-800 bg-[#181b17] px-3 py-2">
        <div className="flex items-center gap-1.5">
          {(
            [
              { id: "model_py", label: "model.py" },
              { id: "config_json", label: "config.json" },
              { id: "verify_py", label: "verify.py" },
            ] as const
          ).map(({ id, label }) => (
            <button
              key={id}
              type="button"
              onClick={() => setFileTab(id)}
              className={`rounded-md px-2.5 py-1 font-mono text-xs transition ${
                fileTab === id
                  ? "bg-zinc-800 text-[#a8cbe6]"
                  : "text-zinc-400 hover:bg-zinc-900 hover:text-zinc-200"
              }`}
            >
              {label}
            </button>
          ))}
          {loading && <Loader2 className="ml-2 h-3.5 w-3.5 animate-spin text-[#6fa8d1]" />}
        </div>

        <div className="flex items-center gap-2">
          {torchAvailable && (
            <button
              type="button"
              disabled={!codegen?.valid || verifyingMeta}
              onClick={onVerifyMeta}
              className="flex items-center gap-1.5 rounded-md border border-[#7d9180]/40 bg-[#7d9180]/15 px-2.5 py-1 text-xs font-medium text-[#c9d6c9] transition hover:bg-[#7d9180]/25 disabled:opacity-40"
            >
              {verifyingMeta ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Cpu className="h-3.5 w-3.5" />
              )}
              {t("Run torch.device(\"meta\") Parity Check")}
            </button>
          )}
          <button
            type="button"
            disabled={!content}
            onClick={handleCopy}
            className="flex items-center gap-1 rounded-md border border-zinc-700 bg-zinc-800 px-2.5 py-1 text-xs text-zinc-200 hover:border-zinc-600 disabled:opacity-40"
          >
            {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
            {copied ? t("Copied") : t("Copy")}
          </button>
          <button
            type="button"
            disabled={!content}
            onClick={handleDownload}
            className="flex items-center gap-1 rounded-md border border-zinc-700 bg-zinc-800 px-2.5 py-1 text-xs text-zinc-200 hover:border-zinc-600 disabled:opacity-40"
          >
            <Download className="h-3.5 w-3.5" />
            {t("Download")}
          </button>
        </div>
      </div>

      {/* Meta Verification Result Banner */}
      {metaResult && (
        <div
          className={`flex items-center justify-between border-b px-4 py-2 font-mono text-xs ${
            metaResult.verified
              ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-200"
              : "border-rose-500/30 bg-rose-500/10 text-rose-200"
          }`}
        >
          <div className="flex items-center gap-2">
            {metaResult.verified ? (
              <CheckCircle2 className="h-4 w-4 text-emerald-400" />
            ) : (
              <XCircle className="h-4 w-4 text-rose-400" />
            )}
            {metaResult.verified ? (
              <span>
                {t("Verified on torch.device(\"meta\") with exact parity:")}{" "}
                <strong>{metaResult.actual_params?.toLocaleString()}</strong> {t("params")}, logits=
                {JSON.stringify(metaResult.logits_shape)}
              </span>
            ) : (
              <span>{metaResult.error ?? t("Meta verification failed")}</span>
            )}
          </div>
          {metaResult.elapsed_ms !== null && (
            <span className="text-[14px] opacity-80">{metaResult.elapsed_ms} ms</span>
          )}
        </div>
      )}

      {/* Code Content */}
      {codegen && !codegen.valid ? (
        <div className="flex flex-1 flex-col items-center justify-center p-8 text-center">
          <XCircle className="h-10 w-10 text-rose-400" />
          <div className="mt-3 text-sm font-semibold text-zinc-100">
            {t("Codegen Blocked by Architecture Errors")}
          </div>
          <div className="mt-2 max-w-md space-y-1.5 text-left font-mono text-xs text-rose-300">
            {codegen.diagnostics
              .filter((d) => d.severity === "error")
              .map((d, i) => (
                <div key={i} className="rounded border border-rose-500/30 bg-rose-500/10 p-2">
                  [{d.code}] {d.location}: {d.message}
                </div>
              ))}
          </div>
        </div>
      ) : (
        <div className="flex-1 overflow-auto p-4">
          <pre className="font-mono text-xs leading-5 text-zinc-200">
            {content.split("\n").map((line, idx) => (
              <div key={idx} className="flex hover:bg-zinc-800/40">
                <span className="mr-4 w-10 shrink-0 select-none text-right text-zinc-600 tabular-nums">
                  {idx + 1}
                </span>
                <span className="whitespace-pre">
                  {fileTab === "config_json" ? line : highlightPythonLine(line)}
                </span>
              </div>
            ))}
          </pre>
        </div>
      )}
      {downloadNotice && (
        <Toast
          title={t("Download started")}
          detail={`${downloadNotice} · ${t("Check your Downloads folder.")}`}
        />
      )}
    </div>
  );
}
