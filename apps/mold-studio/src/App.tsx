import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
import { useI18n } from "./i18n";
import { ActivityRail, type WorkspaceTab } from "./components/ActivityRail";
import { ArchitectureCanvas } from "./components/ArchitectureCanvas";
import { CodeView } from "./components/CodeView";
import { DataCuratorView } from "./components/DataCuratorView";
import { EvalSuiteView } from "./components/EvalSuiteView";
import { InspectorPanel } from "./components/InspectorPanel";
import { JsonSpecView } from "./components/JsonSpecView";
import { PlaygroundView } from "./components/PlaygroundView";
import { PostTrainView } from "./components/PostTrainView";
import { TelemetryDashboard } from "./components/TelemetryDashboard";
import { TokenizerLabView } from "./components/TokenizerLabView";
import { TopBar } from "./components/TopBar";
import { TrainWorkbenchView } from "./components/TrainWorkbenchView";
import type {
  AnalysisReport,
  ArchitectureSpec,
  CodegenResponse,
  MetaVerifyResponse,
  PresetSummary,
  SelectionTarget,
  TrainingSimConfig,
} from "./types";

const DEFAULT_SIM: TrainingSimConfig = {
  precision: "bf16",
  optimizer: "adamw",
  micro_batch_size: 4,
  seq_len: null,
  grad_accum_steps: 1,
  activation_checkpointing: "selective",
  flash_attention: true,
  parallelism: { dp: 1, tp: 1, zero_stage: 0 },
  total_tokens: null,
  mfu: 0.35,
  hardware_ids: null,
};

export function App() {
  const { t } = useI18n();
  const [spec, setSpec] = useState<ArchitectureSpec | null>(null);
  const [archFile, setArchFile] = useState<string | null>(null);
  const [presets, setPresets] = useState<PresetSummary[]>([]);
  const [torchAvailable, setTorchAvailable] = useState(false);
  const [mlxAvailable, setMlxAvailable] = useState(false);

  const [sim, setSim] = useState<TrainingSimConfig>(DEFAULT_SIM);
  const [report, setReport] = useState<AnalysisReport | null>(null);
  const [codegen, setCodegen] = useState<CodegenResponse | null>(null);
  const [metaResult, setMetaResult] = useState<MetaVerifyResponse | null>(null);

  const [activeTab, setActiveTab] = useState<WorkspaceTab>("composer");
  const [playgroundCkpt, setPlaygroundCkpt] = useState<string | null>(null);
  const [selectedDatasetPath, setSelectedDatasetPath] = useState<string | null>(null);
  const [evalComparePair, setEvalComparePair] = useState<{
    base: string;
    candidate: string;
  } | null>(null);
  const [selected, setSelected] = useState<SelectionTarget>({
    kind: "block",
    stageIdx: 0,
    blockIdx: 0,
  });

  const [analyzing, setAnalyzing] = useState(false);
  const [loadingCodegen, setLoadingCodegen] = useState(false);
  const [verifyingMeta, setVerifyingMeta] = useState(false);
  const [dirty, setDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [bootError, setBootError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [bootAttempt, setBootAttempt] = useState(0);

  const reqSeqRef = useRef(0);

  // Initial boot: load health, presets, and active workspace spec
  useEffect(() => {
    let cancelled = false;
    setBootError(null);
    (async () => {
      try {
        const [health, presetList, ws] = await Promise.all([
          api.health(),
          api.listPresets(),
          api.getWorkspace(),
        ]);
        if (cancelled) return;
        setTorchAvailable(health.torch_available);
        setMlxAvailable(health.mlx_available);
        setPresets(presetList);
        setSpec(ws.spec);
        setArchFile(ws.arch_file);
        setSim((prev) => ({ ...prev, seq_len: ws.spec.max_seq_len }));
      } catch (err) {
        if (!cancelled) {
          setBootError(err instanceof Error ? err.message : String(err));
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [bootAttempt]);

  // Debounced live analysis + codegen whenever spec or sim changes
  useEffect(() => {
    if (!spec) return;
    const reqId = ++reqSeqRef.current;
    setAnalyzing(true);
    setLoadingCodegen(true);

    const timer = window.setTimeout(async () => {
      try {
        const [rep, cg] = await Promise.all([api.analyze(spec, sim), api.codegen(spec)]);
        if (reqId !== reqSeqRef.current) return;
        setReport(rep);
        setCodegen(cg);
        setActionError(null);
      } catch (err) {
        if (reqId === reqSeqRef.current) {
          setActionError(
            `Live analysis error: ${err instanceof Error ? err.message : String(err)}`,
          );
        }
      } finally {
        if (reqId === reqSeqRef.current) {
          setAnalyzing(false);
          setLoadingCodegen(false);
        }
      }
    }, 110);

    return () => window.clearTimeout(timer);
  }, [spec, sim]);

  const handleSpecChange = useCallback((next: ArchitectureSpec) => {
    setSpec(next);
    setDirty(true);
    setMetaResult(null);
  }, []);

  const handleLoadPreset = useCallback(async (presetName: string) => {
    try {
      setActionError(null);
      const loaded = await api.getPreset(presetName);
      setSpec(loaded);
      setSim((prev) => ({ ...prev, seq_len: loaded.max_seq_len }));
      setSelected({ kind: "block", stageIdx: 0, blockIdx: 0 });
      setDirty(true);
      setMetaResult(null);
    } catch (err) {
      setActionError(
        `Failed to load preset '${presetName}': ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  }, []);

  const handleSave = useCallback(async () => {
    if (!spec || !archFile) return;
    setSaving(true);
    setActionError(null);
    try {
      await api.saveWorkspace(spec);
      setDirty(false);
    } catch (err) {
      setActionError(`Failed to save workspace: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setSaving(false);
    }
  }, [spec, archFile]);

  const handleVerifyMeta = useCallback(async () => {
    if (!spec) return;
    setVerifyingMeta(true);
    setActionError(null);
    try {
      const res = await api.verifyMeta(spec);
      setMetaResult(res);
    } catch (err) {
      setActionError(`Meta verification failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setVerifyingMeta(false);
    }
  }, [spec]);

  const handleDownloadModel = useCallback(() => {
    if (!spec || !codegen?.model_py) return;
    const blob = new Blob([codegen.model_py], { type: "text/x-python;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${spec.name}_model.py`;
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }, [spec, codegen]);

  const handleAddStage = useCallback(() => {
    if (!spec) return;
    const nHeads = Math.max(1, Math.floor(spec.d_model / 64));
    const newStage = {
      name: `stage_${spec.stages.length + 1}`,
      repeat: 4,
      blocks: [
        {
          name: "decoder",
          norm_position: "pre" as const,
          norm: { type: "rms_norm" as const, eps: 1e-6, bias: false },
          mixer: {
            type: "attention" as const,
            n_heads: nHeads,
            n_kv_heads: nHeads % 4 === 0 ? nHeads / 4 : nHeads,
            head_dim: 64,
            bias: false,
            qk_norm: true,
            sliding_window: null,
            dropout: 0,
          },
          ffn: {
            type: "dense" as const,
            activation: "swiglu" as const,
            intermediate_size: Math.ceil((spec.d_model * 8) / 3 / 64) * 64,
            bias: false,
          },
        },
      ],
    };
    const nextStages = [...spec.stages, newStage];
    handleSpecChange({ ...spec, stages: nextStages });
    setSelected({ kind: "stage", stageIdx: nextStages.length - 1 });
  }, [spec, handleSpecChange]);

  const handleAddBlock = useCallback(
    (stageIdx: number) => {
      if (!spec) return;
      const stage = spec.stages[stageIdx];
      if (!stage) return;
      const template = structuredClone(stage.blocks[stage.blocks.length - 1]);
      template.name = `block_${stage.blocks.length + 1}`;
      const nextStages = spec.stages.map((s, idx) =>
        idx === stageIdx ? { ...s, blocks: [...s.blocks, template] } : s,
      );
      handleSpecChange({ ...spec, stages: nextStages });
      setSelected({ kind: "block", stageIdx, blockIdx: stage.blocks.length });
    },
    [spec, handleSpecChange],
  );

  if (bootError) {
    return (
      <div className="flex h-full flex-col items-center justify-center bg-[#10120f] p-6 text-center">
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-6">
          <div className="text-sm font-semibold text-rose-300">
            {t("Could not connect to Mold Server")}
          </div>
          <div className="mt-2 font-mono text-xs text-zinc-300">{bootError}</div>
          <div className="mt-3 font-mono text-[14px] text-zinc-400">
            {t("Start the backend with: uv run mold studio")}
          </div>
          <button
            type="button"
            onClick={() => setBootAttempt((n) => n + 1)}
            className="mt-4 rounded-md border border-rose-400/40 bg-rose-500/20 px-3 py-1.5 text-xs font-medium text-rose-200 hover:bg-rose-500/30"
          >
            {t("Retry Connection")}
          </button>
        </div>
      </div>
    );
  }

  if (!spec) {
    return (
      <div className="flex h-full items-center justify-center bg-[#10120f] font-mono text-xs text-zinc-400">
        {t("Initializing Mold Studio…")}
      </div>
    );
  }

  return (
    <div className="flex h-full flex-col bg-[#10120f] text-zinc-100">
      <TopBar
        modelName={spec.name}
        onModelNameChange={(name) => handleSpecChange({ ...spec, name })}
        presets={presets}
        onLoadPreset={handleLoadPreset}
        activeTab={activeTab}
        report={report}
        analyzing={analyzing}
        archFile={archFile}
        dirty={dirty}
        saving={saving}
        onSave={handleSave}
        onDownloadModel={handleDownloadModel}
        torchAvailable={torchAvailable}
        verifyingMeta={verifyingMeta}
        metaResult={metaResult}
        onVerifyMeta={handleVerifyMeta}
      />

      {actionError && (
        <div
          role="alert"
          className="flex items-center justify-between gap-3 border-b border-rose-500/30 bg-rose-500/10 px-4 py-1.5 text-xs text-rose-200"
        >
          <span className="truncate font-mono">{actionError}</span>
          <button
            type="button"
            onClick={() => setActionError(null)}
            className="shrink-0 rounded px-1.5 py-0.5 text-[14px] text-rose-300 hover:bg-rose-500/20"
          >
            Dismiss
          </button>
        </div>
      )}

      <div className="flex min-h-0 min-w-0 flex-1 overflow-hidden">
        <ActivityRail activeTab={activeTab} onTabChange={setActiveTab} />

        {activeTab === "composer" || activeTab === "code" || activeTab === "json" ? (
          <div className="flex min-h-0 min-w-0 flex-1 overflow-hidden">
            <InspectorPanel
              spec={spec}
              selected={selected}
              onChange={handleSpecChange}
              onSelect={setSelected}
            />

            <main className="min-h-0 min-w-0 flex-1 overflow-hidden">
              {activeTab === "composer" && (
                <ArchitectureCanvas
                  spec={spec}
                  selectedTarget={selected}
                  onSelect={setSelected}
                  onAddStage={handleAddStage}
                  onAddBlock={handleAddBlock}
                />
              )}
              {activeTab === "code" && (
                <CodeView
                  codegen={codegen}
                  loading={loadingCodegen}
                  torchAvailable={torchAvailable}
                  verifyingMeta={verifyingMeta}
                  metaResult={metaResult}
                  onVerifyMeta={handleVerifyMeta}
                  modelName={spec.name}
                />
              )}
              {activeTab === "json" && <JsonSpecView spec={spec} onApply={handleSpecChange} />}
            </main>

            <TelemetryDashboard report={report} sim={sim} onSimChange={setSim} />
          </div>
        ) : (
          <div className="flex min-h-0 min-w-0 flex-1 overflow-hidden">
            {activeTab === "curator" && (
              <DataCuratorView
                onUseDatasetForTrain={(dsPath) => {
                  setSelectedDatasetPath(dsPath);
                  setActiveTab("train");
                }}
              />
            )}
            {activeTab === "tokenizer" && <TokenizerLabView />}
            {activeTab === "train" && (
              <TrainWorkbenchView
                spec={spec}
                mlxAvailable={mlxAvailable}
                initialDatasetPath={selectedDatasetPath}
                onOpenPlayground={(ckptDir) => {
                  setPlaygroundCkpt(ckptDir);
                  setActiveTab("playground");
                }}
              />
            )}
            {activeTab === "posttrain" && (
              <PostTrainView
                onOpenPlayground={(ckptDir) => {
                  setPlaygroundCkpt(ckptDir);
                  setActiveTab("playground");
                }}
                onCompareInEval={(base, candidate) => {
                  setEvalComparePair({ base, candidate });
                  setActiveTab("eval");
                }}
              />
            )}
            {activeTab === "eval" && <EvalSuiteView initialCompare={evalComparePair} />}
            {activeTab === "playground" && (
              <PlaygroundView initialCheckpointDir={playgroundCkpt} />
            )}
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
