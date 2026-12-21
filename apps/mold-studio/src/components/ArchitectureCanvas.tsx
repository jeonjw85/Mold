import { useEffect, useMemo } from "react";
import {
  Background,
  BackgroundVariant,
  Controls,
  Handle,
  MarkerType,
  Panel,
  Position,
  ReactFlow,
  useReactFlow,
  type BuiltInEdge,
  type Node,
  type NodeProps,
} from "@xyflow/react";
import { Plus, Repeat, Settings2 } from "lucide-react";
import { useI18n } from "../i18n";
import { fmtNum } from "../format";
import type {
  ArchitectureSpec,
  BlockSpec,
  BlockStage,
  SelectionTarget,
} from "../types";

interface EmbeddingNodeData extends Record<string, unknown> {
  spec: ArchitectureSpec;
  selectedTarget: SelectionTarget;
  onSelect: (t: SelectionTarget) => void;
}

function EmbeddingNode({ data }: NodeProps<Node<EmbeddingNodeData>>) {
  const { t } = useI18n();
  const { spec, selectedTarget, onSelect } = data;
  const active = selectedTarget.kind === "embedding" || selectedTarget.kind === "global";
  const embParams =
    spec.vocab_size * spec.d_model +
    (spec.pos_encoding.type === "learned_abs" ? spec.max_seq_len * spec.d_model : 0);

  return (
    <div
      onClick={() => onSelect({ kind: "embedding" })}
      className={`w-[380px] cursor-pointer rounded-lg border bg-[#1a1d19] p-3.5 shadow-sm transition ${
        active
          ? "border-[#6fa8d1] ring-1 ring-[#6fa8d1]/30"
          : "border-zinc-700/80 hover:border-zinc-500"
      }`}
    >
      <div className="flex items-center justify-between">
        <span className="text-[13px] font-semibold text-[#6fa8d1]">
          {t("Input Embedding")}
        </span>
        <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[13px] text-zinc-300 tabular-nums">
          {fmtNum(embParams)} {t("params")}
        </span>
      </div>
      <div className="mt-1.5 flex items-baseline justify-between">
        <span className="text-sm font-semibold text-zinc-100">TokenEmbedding</span>
        <span className="font-mono text-xs text-zinc-400 tabular-nums">
          {spec.vocab_size.toLocaleString()} × {spec.d_model}
        </span>
      </div>
      <div className="mt-2 flex flex-wrap gap-1.5 text-[13px]">
        <span className="rounded border border-[#4f8fbf]/30 bg-[#4f8fbf]/10 px-1.5 py-0.5 font-mono text-[#a8cbe6]">
          pos: {spec.pos_encoding.type}
          {spec.pos_encoding.type === "rope" ? ` θ=${fmtNum(spec.pos_encoding.rope_theta, 0)}` : ""}
        </span>
        <span className="rounded border border-zinc-700 bg-zinc-800/80 px-1.5 py-0.5 font-mono text-zinc-300">
          L={spec.max_seq_len.toLocaleString()}
        </span>
        {spec.tie_word_embeddings && (
          <span className="rounded border border-[#7d9180]/40 bg-[#7d9180]/10 px-1.5 py-0.5 font-mono text-[#b8c7b9]">
            {t("weight-tied")}
          </span>
        )}
      </div>
      <Handle
        type="source"
        position={Position.Bottom}
        id="out"
        className="!h-2.5 !w-2.5 !border-2 !border-[#6fa8d1] !bg-[#10120f]"
      />
      <Handle
        type="source"
        position={Position.Right}
        id="tie"
        className="!h-2 !w-2 !border !border-[#9aae9c] !bg-[#7d9180]"
      />
    </div>
  );
}

function mixerBadge(block: BlockSpec, dModel: number) {
  const m = block.mixer;
  if (m.type === "attention") {
    const kind =
      m.n_kv_heads === m.n_heads ? "MHA" : m.n_kv_heads === 1 ? "MQA" : "GQA";
    const hd = m.head_dim ?? Math.max(1, Math.floor(dModel / m.n_heads));
    return {
      label: `${kind} ${m.n_heads}Q/${m.n_kv_heads}KV · d=${hd}`,
      extra: [
        m.qk_norm ? "QK-Norm" : null,
        m.sliding_window ? `SW=${m.sliding_window}` : null,
      ]
        .filter(Boolean)
        .join(" · "),
      cls: "border-[#4f8fbf]/35 bg-[#4f8fbf]/10 text-[#a8cbe6]",
    };
  }
  if (m.type === "mla") {
    return {
      label: `MLA ${m.n_heads}H · c_KV=${m.kv_lora_rank}`,
      extra: `nope=${m.qk_nope_head_dim} + rope=${m.qk_rope_head_dim}`,
      cls: "border-[#7d9180]/40 bg-[#7d9180]/15 text-[#c9d6c9]",
    };
  }
  return {
    label: `SSM expand=${m.expand}x · N=${m.d_state}`,
    extra: `conv=${m.d_conv}`,
    cls: "border-emerald-500/40 bg-emerald-500/15 text-emerald-300",
  };
}

function ffnBadge(block: BlockSpec) {
  const f = block.ffn;
  if (f.type === "dense") {
    return {
      label: `${f.activation.toUpperCase()} (${f.intermediate_size})`,
      cls: "border-zinc-600/70 bg-zinc-800/80 text-zinc-200",
    };
  }
  const shared = f.num_shared_experts > 0 ? ` +${f.num_shared_experts}S` : "";
  return {
    label: `MoE ${f.num_experts}E top-${f.top_k}${shared} · ${f.intermediate_size}`,
    cls: "border-amber-500/40 bg-amber-500/15 text-amber-200",
  };
}

interface StageNodeData extends Record<string, unknown> {
  stage: BlockStage;
  stageIdx: number;
  dModel: number;
  selectedTarget: SelectionTarget;
  onSelect: (t: SelectionTarget) => void;
  onAddBlock: (stageIdx: number) => void;
}

function StageNode({ data }: NodeProps<Node<StageNodeData>>) {
  const { t } = useI18n();
  const { stage, stageIdx, dModel, selectedTarget, onSelect, onAddBlock } = data;
  const stageSelected =
    selectedTarget.kind === "stage" && selectedTarget.stageIdx === stageIdx;

  return (
    <div
      className={`w-[400px] rounded-lg border bg-[#181b17] shadow-sm transition ${
        stageSelected
          ? "border-[#6fa8d1] ring-1 ring-[#6fa8d1]/25"
          : "border-zinc-700/80 hover:border-zinc-600"
      }`}
    >
      <Handle
        type="target"
        position={Position.Top}
        className="!h-2.5 !w-2.5 !border-2 !border-zinc-400 !bg-[#10120f]"
      />

      {/* Stage Header */}
      <div
        onClick={() => onSelect({ kind: "stage", stageIdx })}
        className="flex cursor-pointer items-center justify-between border-b border-zinc-800 px-3.5 py-2.5"
      >
        <div className="flex items-center gap-2">
          <Repeat className="h-3.5 w-3.5 text-[#6fa8d1]" />
          <span className="text-xs font-semibold text-zinc-100">{stage.name}</span>
          <span className="rounded bg-[#4f8fbf]/15 px-1.5 py-0.5 font-mono text-[13px] font-semibold text-[#a8cbe6] tabular-nums">
            ×{stage.repeat}
          </span>
        </div>
        <span className="font-mono text-[13px] text-zinc-400 tabular-nums">
          {t("{count} layers", { count: stage.repeat * stage.blocks.length })}
        </span>
      </div>

      {/* Inner Block Cycle */}
      <div className="space-y-2 p-3">
        {stage.blocks.map((block, blockIdx) => {
          const isBlockSelected =
            selectedTarget.kind === "block" &&
            selectedTarget.stageIdx === stageIdx &&
            selectedTarget.blockIdx === blockIdx;
          const m = mixerBadge(block, dModel);
          const f = ffnBadge(block);

          return (
            <div
              key={`${stageIdx}-${blockIdx}`}
              onClick={(e) => {
                e.stopPropagation();
                onSelect({ kind: "block", stageIdx, blockIdx });
              }}
              className={`cursor-pointer rounded border p-2.5 transition ${
                isBlockSelected
                  ? "border-[#6fa8d1] bg-zinc-800/80 ring-1 ring-[#6fa8d1]/30"
                  : "border-zinc-800 bg-[#1d201c] hover:border-zinc-600"
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="font-mono text-[14px] font-medium text-zinc-200">
                  {blockIdx + 1}. {block.name}
                </span>
                <span className="font-mono text-[13px] text-zinc-400">
                  {block.norm_position}-{block.norm.type === "rms_norm" ? "RMSNorm" : "LN"}
                </span>
              </div>

              <div className="mt-2 flex flex-col gap-1.5">
                <div
                  className={`flex items-center justify-between rounded border px-2 py-1 font-mono text-[13px] ${m.cls}`}
                >
                  <span>{m.label}</span>
                  {m.extra && <span className="opacity-75">{m.extra}</span>}
                </div>
                <div className={`rounded border px-2 py-1 font-mono text-[13px] ${f.cls}`}>
                  {f.label}
                </div>
              </div>
            </div>
          );
        })}

        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            onAddBlock(stageIdx);
          }}
          className="flex w-full items-center justify-center gap-1 rounded-md border border-dashed border-zinc-700 py-1.5 text-[14px] text-zinc-400 transition hover:border-[#4f8fbf]/60 hover:bg-[#4f8fbf]/5 hover:text-[#a8cbe6]"
        >
          <Plus className="h-3 w-3" />
          {t("Add Block to Cycle")}
        </button>
      </div>

      <Handle
        type="source"
        position={Position.Bottom}
        className="!h-2.5 !w-2.5 !border-2 !border-[#6fa8d1] !bg-[#10120f]"
      />
    </div>
  );
}

interface TerminalNodeData extends Record<string, unknown> {
  title: string;
  subtitle: string;
  badge: string;
  target: SelectionTarget;
  selectedTarget: SelectionTarget;
  onSelect: (t: SelectionTarget) => void;
  showTieTarget?: boolean;
}

function TerminalNode({ data }: NodeProps<Node<TerminalNodeData>>) {
  const { title, subtitle, badge, target, selectedTarget, onSelect, showTieTarget } = data;
  const active = selectedTarget.kind === target.kind;

  return (
    <div
      onClick={() => onSelect(target)}
      className={`w-[380px] cursor-pointer rounded-lg border bg-[#1a1d19] px-3.5 py-3 shadow-sm transition ${
        active
          ? "border-[#6fa8d1] ring-1 ring-[#6fa8d1]/30"
          : "border-zinc-700/80 hover:border-zinc-500"
      }`}
    >
      <Handle
        type="target"
        position={Position.Top}
        id="in"
        className="!h-2.5 !w-2.5 !border-2 !border-zinc-400 !bg-[#10120f]"
      />
      {showTieTarget && (
        <Handle
          type="target"
          position={Position.Right}
          id="tie"
          className="!h-2 !w-2 !border !border-[#9aae9c] !bg-[#7d9180]"
        />
      )}
      <div className="flex items-center justify-between">
        <div>
          <div className="text-xs font-semibold text-zinc-100">{title}</div>
          <div className="mt-0.5 font-mono text-[14px] text-zinc-400">{subtitle}</div>
        </div>
        <span className="rounded border border-zinc-700 bg-zinc-800 px-2 py-0.5 font-mono text-[13px] text-zinc-300">
          {badge}
        </span>
      </div>
      {target.kind === "final_norm" && (
        <Handle
          type="source"
          position={Position.Bottom}
          id="out"
          className="!h-2.5 !w-2.5 !border-2 !border-[#6fa8d1] !bg-[#10120f]"
        />
      )}
    </div>
  );
}

const NODE_TYPES = {
  embedding: EmbeddingNode,
  stage: StageNode,
  terminal: TerminalNode,
};

function FitViewOnLayout({ layoutKey }: { layoutKey: string }) {
  const { fitView } = useReactFlow();
  useEffect(() => {
    const id = window.requestAnimationFrame(() => {
      fitView({ padding: 0.22, maxZoom: 1.0, duration: 220 });
    });
    return () => window.cancelAnimationFrame(id);
  }, [layoutKey, fitView]);
  return null;
}

interface ArchitectureCanvasProps {
  spec: ArchitectureSpec;
  selectedTarget: SelectionTarget;
  onSelect: (target: SelectionTarget) => void;
  onAddStage: () => void;
  onAddBlock: (stageIdx: number) => void;
}

export function ArchitectureCanvas({
  spec,
  selectedTarget,
  onSelect,
  onAddStage,
  onAddBlock,
}: ArchitectureCanvasProps) {
  const { t } = useI18n();
  const { nodes, edges } = useMemo(() => {
    const builtNodes: Node[] = [];
    const builtEdges: BuiltInEdge[] = [];

    let y = 32;
    builtNodes.push({
      id: "embedding",
      type: "embedding",
      position: { x: 100, y },
      draggable: false,
      data: { spec, selectedTarget, onSelect },
    });
    y += 155;

    let prevId = "embedding";
    spec.stages.forEach((stage, stageIdx) => {
      const id = `stage-${stageIdx}`;
      builtNodes.push({
        id,
        type: "stage",
        position: { x: 90, y },
        draggable: false,
        data: {
          stage,
          stageIdx,
          dModel: spec.d_model,
          selectedTarget,
          onSelect,
          onAddBlock,
        },
      });
      builtEdges.push({
        id: `e-${prevId}-${id}`,
        source: prevId,
        target: id,
        sourceHandle: prevId === "embedding" ? "out" : undefined,
        type: "smoothstep",
        pathOptions: { borderRadius: 4 },
        style: { stroke: "#8fa692", strokeWidth: 1.75 },
        markerEnd: { type: MarkerType.ArrowClosed, color: "#8fa692" },
      });
      // Dynamic height estimation so stacked stages never overlap
      y += 105 + stage.blocks.length * 108 + 56;
      prevId = id;
    });

    builtNodes.push({
      id: "final_norm",
      type: "terminal",
      position: { x: 100, y },
      draggable: false,
      data: {
        title: t("Final Normalization"),
        subtitle: `${spec.final_norm.type === "rms_norm" ? "RMSNorm" : "LayerNorm"} (eps=${spec.final_norm.eps})`,
        badge: `d=${spec.d_model}`,
        target: { kind: "final_norm" },
        selectedTarget,
        onSelect,
      },
    });
    builtEdges.push({
      id: `e-${prevId}-final_norm`,
      source: prevId,
      target: "final_norm",
      targetHandle: "in",
      type: "smoothstep",
      pathOptions: { borderRadius: 4 },
      style: { stroke: "#8fa692", strokeWidth: 1.75 },
      markerEnd: { type: MarkerType.ArrowClosed, color: "#8fa692" },
    });
    y += 105;

    builtNodes.push({
      id: "lm_head",
      type: "terminal",
      position: { x: 100, y },
      draggable: false,
      data: {
        title: t("LM Head Projection"),
        subtitle: `${spec.d_model} → ${spec.vocab_size.toLocaleString()} ${t("logits")}`,
        badge: spec.tie_word_embeddings ? t("TIED") : `${fmtNum(spec.d_model * spec.vocab_size)}`,
        target: { kind: "lm_head" },
        selectedTarget,
        onSelect,
        showTieTarget: spec.tie_word_embeddings,
      },
    });
    builtEdges.push({
      id: "e-final_norm-lm_head",
      source: "final_norm",
      sourceHandle: "out",
      target: "lm_head",
      targetHandle: "in",
      type: "smoothstep",
      pathOptions: { borderRadius: 4 },
      style: { stroke: "#8fa692", strokeWidth: 1.75 },
      markerEnd: { type: MarkerType.ArrowClosed, color: "#8fa692" },
    });

    if (spec.tie_word_embeddings) {
      builtEdges.push({
        id: "e-weight-tie",
        source: "embedding",
        sourceHandle: "tie",
        target: "lm_head",
        targetHandle: "tie",
        type: "smoothstep",
        pathOptions: { offset: 76, borderRadius: 16 },
        zIndex: 20,
        animated: true,
        label: t("tied weights"),
        labelStyle: { fill: "#a8cbe6", fontSize: 10, fontFamily: "monospace" },
        labelBgStyle: { fill: "#1a1d19", fillOpacity: 0.96 },
        labelBgPadding: [7, 3],
        labelBgBorderRadius: 2,
        style: { stroke: "#4f8fbf", strokeWidth: 1.25, strokeDasharray: "4 4" },
      });
    }

    return { nodes: builtNodes, edges: builtEdges };
  }, [spec, selectedTarget, onSelect, onAddBlock, t]);

  const layoutKey = `${spec.name}:${spec.stages.map((s) => s.blocks.length).join(",")}:${spec.tie_word_embeddings}`;

  return (
    <div className="relative h-full w-full">
      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={NODE_TYPES}
        fitView
        fitViewOptions={{ padding: 0.22, maxZoom: 1.0 }}
        minZoom={0.35}
        maxZoom={1.6}
        proOptions={{ hideAttribution: true }}
      >
        <FitViewOnLayout layoutKey={layoutKey} />
        <Background variant={BackgroundVariant.Dots} gap={20} size={1} color="#252a23" />
        <Controls position="bottom-left" showInteractive={false} />
        <Panel position="top-left" className="flex items-center gap-2">
          <button
            type="button"
            onClick={onAddStage}
            className="flex items-center gap-1.5 rounded-md border border-zinc-700 bg-[#1a1d19]/95 px-2.5 py-1.5 text-xs font-medium text-zinc-200 shadow-sm backdrop-blur transition hover:border-[#4f8fbf]/60 hover:text-[#a8cbe6]"
          >
            <Plus className="h-3.5 w-3.5" />
            {t("Add Stage")}
          </button>
          <button
            type="button"
            onClick={() => onSelect({ kind: "global" })}
            className="flex items-center gap-1.5 rounded-md border border-zinc-800 bg-[#1a1d19]/90 px-2.5 py-1.5 text-xs text-zinc-400 shadow-sm backdrop-blur transition hover:border-zinc-600 hover:text-zinc-200"
          >
            <Settings2 className="h-3.5 w-3.5 text-zinc-400" />
            {t("Global Config")}
          </button>
        </Panel>
      </ReactFlow>
    </div>
  );
}
