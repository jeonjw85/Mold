import { useEffect, useState } from "react";
import { Copy, Plus, Sliders, Trash2, Wand2 } from "lucide-react";
import type {
  ActivationType,
  ArchitectureSpec,
  AttentionMixer,
  BlockSpec,
  DenseFfn,
  FfnSpec,
  MixerSpec,
  MlaMixer,
  MoEFfn,
  NormConfig,
  PosEncodingType,
  ResidualScaling,
  RopeStyle,
  SelectionTarget,
  SsmMixer,
} from "../types";

interface InspectorPanelProps {
  spec: ArchitectureSpec;
  selected: SelectionTarget;
  onChange: (next: ArchitectureSpec) => void;
  onSelect: (target: SelectionTarget) => void;
}

function NumberInput({
  label,
  value,
  min = 1,
  max,
  step = 1,
  onChange,
  hint,
}: {
  label: string;
  value: number;
  min?: number;
  max?: number;
  step?: number;
  onChange: (val: number) => void;
  hint?: string;
}) {
  const [draft, setDraft] = useState(String(Number.isFinite(value) ? value : 0));

  useEffect(() => {
    setDraft(String(Number.isFinite(value) ? value : 0));
  }, [value]);

  return (
    <label className="block">
      <div className="mb-1 flex items-center justify-between text-[11px] text-slate-400">
        <span>{label}</span>
        {hint && <span className="font-mono text-[10px] text-slate-500">{hint}</span>}
      </div>
      <input
        type="number"
        min={min}
        max={max}
        step={step}
        value={draft}
        onChange={(e) => {
          const raw = e.target.value;
          setDraft(raw);
          if (raw.trim() === "") return;
          const parsed = Number(raw);
          if (
            Number.isFinite(parsed) &&
            parsed >= min &&
            (max === undefined || parsed <= max)
          ) {
            onChange(parsed);
          }
        }}
        onBlur={() => {
          const parsed = Number(draft);
          if (
            draft.trim() === "" ||
            !Number.isFinite(parsed) ||
            parsed < min ||
            (max !== undefined && parsed > max)
          ) {
            setDraft(String(Number.isFinite(value) ? value : min));
          }
        }}
        className="w-full rounded-md border border-slate-800 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-slate-100 tabular-nums outline-none focus:border-cyan-500"
      />
    </label>
  );
}

function NonEmptyTextInput({
  label,
  value,
  onChange,
}: {
  label: string;
  value: string;
  onChange: (next: string) => void;
}) {
  const [draft, setDraft] = useState(value);
  useEffect(() => {
    setDraft(value);
  }, [value]);
  return (
    <label className="block flex-1">
      <span className="mb-1 block text-[11px] text-slate-400">{label}</span>
      <input
        type="text"
        value={draft}
        onChange={(e) => {
          const v = e.target.value;
          setDraft(v);
          if (v.trim().length > 0) onChange(v.trim());
        }}
        onBlur={() => {
          if (!draft.trim()) setDraft(value);
        }}
        className="w-full rounded-md border border-slate-800 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-slate-100 outline-none focus:border-cyan-500"
      />
    </label>
  );
}

function ToggleRow({
  label,
  checked,
  onChange,
}: {
  label: string;
  checked: boolean;
  onChange: (v: boolean) => void;
}) {
  return (
    <label className="flex cursor-pointer items-center justify-between rounded-md border border-slate-800/80 bg-slate-950/60 px-2.5 py-1.5">
      <span className="text-xs text-slate-300">{label}</span>
      <input
        type="checkbox"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
        className="h-3.5 w-3.5 accent-cyan-400"
      />
    </label>
  );
}

function NormEditor({
  title,
  norm,
  onChange,
}: {
  title: string;
  norm: NormConfig;
  onChange: (next: NormConfig) => void;
}) {
  return (
    <div className="space-y-2 rounded-lg border border-slate-800/80 bg-slate-900/40 p-2.5">
      <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
        {title}
      </div>
      <div className="grid grid-cols-2 gap-2">
        <label className="block">
          <span className="mb-1 block text-[11px] text-slate-400">Type</span>
          <select
            value={norm.type}
            onChange={(e) =>
              onChange({
                ...norm,
                type: e.target.value as NormConfig["type"],
                bias: e.target.value === "rms_norm" ? false : norm.bias,
              })
            }
            className="w-full rounded-md border border-slate-800 bg-slate-950 px-2 py-1.5 text-xs text-slate-100 outline-none focus:border-cyan-500"
          >
            <option value="rms_norm">RMSNorm</option>
            <option value="layer_norm">LayerNorm</option>
          </select>
        </label>
        <NumberInput
          label="eps"
          value={norm.eps}
          min={1e-8}
          step={1e-6}
          onChange={(v) => onChange({ ...norm, eps: v })}
        />
      </div>
      {norm.type === "layer_norm" && (
        <ToggleRow
          label="LayerNorm Bias"
          checked={norm.bias}
          onChange={(v) => onChange({ ...norm, bias: v })}
        />
      )}
    </div>
  );
}

export function InspectorPanel({
  spec,
  selected,
  onChange,
  onSelect,
}: InspectorPanelProps) {
  const updateBlock = (stageIdx: number, blockIdx: number, nextBlock: BlockSpec) => {
    const stages = spec.stages.map((st, sIdx) =>
      sIdx !== stageIdx
        ? st
        : {
            ...st,
            blocks: st.blocks.map((b, bIdx) => (bIdx === blockIdx ? nextBlock : b)),
          },
    );
    onChange({ ...spec, stages });
  };

  const switchMixerType = (dModel: number, nextType: MixerSpec["type"]): MixerSpec => {
    if (nextType === "attention") {
      const nHeads = Math.max(1, Math.floor(dModel / 64));
      const nKv = nHeads % 4 === 0 ? nHeads / 4 : nHeads;
      return {
        type: "attention",
        n_heads: nHeads,
        n_kv_heads: nKv,
        head_dim: 64,
        bias: false,
        qk_norm: true,
        sliding_window: null,
        dropout: 0,
      } satisfies AttentionMixer;
    }
    if (nextType === "mla") {
      return {
        type: "mla",
        n_heads: Math.max(1, Math.floor(dModel / 64)),
        kv_lora_rank: 128,
        q_lora_rank: 256,
        qk_nope_head_dim: 48,
        qk_rope_head_dim: 16,
        v_head_dim: 64,
        bias: false,
        dropout: 0,
      } satisfies MlaMixer;
    }
    return {
      type: "ssm",
      expand: 2,
      d_state: 16,
      d_conv: 4,
      dt_rank: null,
      bias: false,
    } satisfies SsmMixer;
  };

  const switchFfnType = (dModel: number, nextType: FfnSpec["type"]): FfnSpec => {
    if (nextType === "dense") {
      return {
        type: "dense",
        activation: "swiglu",
        intermediate_size: Math.ceil((dModel * 8) / 3 / 64) * 64,
        bias: false,
      } satisfies DenseFfn;
    }
    return {
      type: "moe",
      activation: "swiglu",
      intermediate_size: Math.max(256, Math.ceil((dModel * 4) / 3 / 64) * 64),
      num_experts: 8,
      top_k: 2,
      num_shared_experts: 1,
      shared_intermediate_size: Math.max(256, Math.ceil((dModel * 4) / 3 / 64) * 64),
      router_aux_loss_coef: 0.01,
      bias: false,
    } satisfies MoEFfn;
  };

  return (
    <aside className="flex h-full w-72 shrink-0 flex-col border-r border-slate-800/90 bg-[#0f131c] xl:w-80">
      <div className="flex items-center justify-between border-b border-slate-800 px-3.5 py-2.5">
        <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
          <Sliders className="h-3.5 w-3.5 text-cyan-400" />
          Inspector
        </div>
        <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-cyan-300">
          {selected.kind === "block"
            ? `stage[${selected.stageIdx}].block[${selected.blockIdx}]`
            : selected.kind === "stage"
              ? `stage[${selected.stageIdx}]`
              : selected.kind}
        </span>
      </div>

      <div className="flex-1 space-y-4 overflow-y-auto p-3.5">
        {/* Global / Embedding / FinalNorm / LMHead */}
        {(selected.kind === "global" ||
          selected.kind === "embedding" ||
          selected.kind === "final_norm" ||
          selected.kind === "lm_head") && (
          <>
            <div className="space-y-2.5">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Core Dimensions
              </div>
              <div className="grid grid-cols-2 gap-2">
                <NumberInput
                  label="d_model"
                  value={spec.d_model}
                  min={64}
                  step={64}
                  onChange={(v) => onChange({ ...spec, d_model: v })}
                />
                <NumberInput
                  label="max_seq_len"
                  value={spec.max_seq_len}
                  min={128}
                  step={512}
                  onChange={(v) => onChange({ ...spec, max_seq_len: v })}
                />
              </div>
              <div className="flex items-end gap-2">
                <div className="flex-1">
                  <NumberInput
                    label="vocab_size"
                    value={spec.vocab_size}
                    min={256}
                    step={64}
                    onChange={(v) => onChange({ ...spec, vocab_size: v })}
                  />
                </div>
                {spec.vocab_size % 64 !== 0 && (
                  <button
                    type="button"
                    onClick={() =>
                      onChange({
                        ...spec,
                        vocab_size: Math.ceil(spec.vocab_size / 64) * 64,
                      })
                    }
                    className="flex h-[30px] items-center gap-1 rounded-md border border-amber-500/40 bg-amber-500/15 px-2 text-[10px] font-medium text-amber-200 hover:bg-amber-500/25"
                    title="Pad vocab_size to multiple of 64 for Tensor Cores"
                  >
                    <Wand2 className="h-3 w-3" />
                    Pad ×64
                  </button>
                )}
              </div>
              <ToggleRow
                label="Tie Word Embeddings (Emb ↔ LM Head)"
                checked={spec.tie_word_embeddings}
                onChange={(v) => onChange({ ...spec, tie_word_embeddings: v })}
              />
              <NumberInput
                label="emb_dropout"
                value={spec.emb_dropout}
                min={0}
                max={0.9}
                step={0.05}
                onChange={(v) => onChange({ ...spec, emb_dropout: v })}
              />
            </div>

            <div className="space-y-2 rounded-lg border border-slate-800/80 bg-slate-900/40 p-2.5">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Positional Encoding
              </div>
              <select
                value={spec.pos_encoding.type}
                onChange={(e) =>
                  onChange({
                    ...spec,
                    pos_encoding: {
                      ...spec.pos_encoding,
                      type: e.target.value as PosEncodingType,
                    },
                  })
                }
                className="w-full rounded-md border border-slate-800 bg-slate-950 px-2 py-1.5 text-xs text-slate-100 outline-none focus:border-cyan-500"
              >
                <option value="rope">RoPE (Rotary)</option>
                <option value="alibi">ALiBi</option>
                <option value="learned_abs">Learned Absolute</option>
                <option value="none">None (NoPE)</option>
              </select>
              {spec.pos_encoding.type === "rope" && (
                <>
                  <div className="grid grid-cols-2 gap-2">
                    <NumberInput
                      label="rope_theta"
                      value={spec.pos_encoding.rope_theta}
                      min={100}
                      step={10000}
                      onChange={(v) =>
                        onChange({
                          ...spec,
                          pos_encoding: { ...spec.pos_encoding, rope_theta: v },
                        })
                      }
                    />
                    <NumberInput
                      label="yarn_scale"
                      value={spec.pos_encoding.yarn_scale}
                      min={1}
                      step={0.5}
                      onChange={(v) =>
                        onChange({
                          ...spec,
                          pos_encoding: { ...spec.pos_encoding, yarn_scale: v },
                        })
                      }
                    />
                  </div>
                  <label className="block">
                    <span className="mb-1 block text-[11px] text-slate-400">rope_style</span>
                    <select
                      value={spec.pos_encoding.rope_style ?? "interleaved"}
                      onChange={(e) =>
                        onChange({
                          ...spec,
                          pos_encoding: {
                            ...spec.pos_encoding,
                            rope_style: e.target.value as RopeStyle,
                          },
                        })
                      }
                      className="w-full rounded-md border border-slate-800 bg-slate-950 px-2 py-1.5 font-mono text-xs text-slate-100 outline-none focus:border-cyan-500"
                    >
                      <option value="interleaved">interleaved (Meta / GGML)</option>
                      <option value="neox">neox (HF Llama / Qwen / Mistral)</option>
                    </select>
                  </label>
                </>
              )}
            </div>

            <NormEditor
              title="Final Normalization"
              norm={spec.final_norm}
              onChange={(norm) => onChange({ ...spec, final_norm: norm })}
            />

            <div className="space-y-2 rounded-lg border border-slate-800/80 bg-slate-900/40 p-2.5">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Initialization
              </div>
              <div className="grid grid-cols-2 gap-2">
                <NumberInput
                  label="init std"
                  value={spec.init.std}
                  min={0.001}
                  step={0.005}
                  onChange={(v) => onChange({ ...spec, init: { ...spec.init, std: v } })}
                />
                <label className="block">
                  <span className="mb-1 block text-[11px] text-slate-400">Residual Scale</span>
                  <select
                    value={spec.init.residual_scaling}
                    onChange={(e) =>
                      onChange({
                        ...spec,
                        init: {
                          ...spec.init,
                          residual_scaling: e.target.value as ResidualScaling,
                        },
                      })
                    }
                    className="w-full rounded-md border border-slate-800 bg-slate-950 px-2 py-1.5 text-xs text-slate-100 outline-none focus:border-cyan-500"
                  >
                    <option value="gpt2">GPT-2 (1/√2L)</option>
                    <option value="mup">μP</option>
                    <option value="none">None</option>
                  </select>
                </label>
              </div>
            </div>
          </>
        )}

        {/* Stage Inspector */}
        {selected.kind === "stage" && spec.stages[selected.stageIdx] && (
          <div className="space-y-3">
            {(() => {
              const idx = selected.stageIdx;
              const stage = spec.stages[idx];
              return (
                <>
                  <NonEmptyTextInput
                    label="Stage Name"
                    value={stage.name}
                    onChange={(nextName) => {
                      const stages = spec.stages.map((s, i) =>
                        i === idx ? { ...s, name: nextName } : s,
                      );
                      onChange({ ...spec, stages });
                    }}
                  />
                  <NumberInput
                    label="Repeat Count (×)"
                    value={stage.repeat}
                    min={1}
                    hint={`Total: ${stage.repeat * stage.blocks.length} layers`}
                    onChange={(v) => {
                      const stages = spec.stages.map((s, i) =>
                        i === idx ? { ...s, repeat: Math.max(1, Math.round(v)) } : s,
                      );
                      onChange({ ...spec, stages });
                    }}
                  />

                  <div className="flex gap-2 pt-1">
                    <button
                      type="button"
                      onClick={() => {
                        const cloned = structuredClone(stage);
                        cloned.name = `${stage.name}_copy`;
                        const stages = [
                          ...spec.stages.slice(0, idx + 1),
                          cloned,
                          ...spec.stages.slice(idx + 1),
                        ];
                        onChange({ ...spec, stages });
                        onSelect({ kind: "stage", stageIdx: idx + 1 });
                      }}
                      className="flex flex-1 items-center justify-center gap-1.5 rounded-md border border-slate-700 bg-slate-800/80 py-1.5 text-xs text-slate-200 hover:border-cyan-500/60"
                    >
                      <Copy className="h-3.5 w-3.5" />
                      Duplicate
                    </button>
                    {spec.stages.length > 1 && (
                      <button
                        type="button"
                        onClick={() => {
                          const stages = spec.stages.filter((_, i) => i !== idx);
                          onChange({ ...spec, stages });
                          onSelect({ kind: "global" });
                        }}
                        className="flex items-center justify-center gap-1 rounded-md border border-rose-500/40 bg-rose-500/10 px-3 py-1.5 text-xs text-rose-300 hover:bg-rose-500/20"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    )}
                  </div>

                  <div className="space-y-1.5 pt-2">
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                      Quick-Add Block
                    </div>
                    <div className="grid grid-cols-3 gap-1.5">
                      {(["attention", "mla", "ssm"] as const).map((mType) => (
                        <button
                          key={mType}
                          type="button"
                          onClick={() => {
                            const newBlock: BlockSpec = {
                              name: `${mType}_block`,
                              norm_position: "pre",
                              norm: { type: "rms_norm", eps: 1e-6, bias: false },
                              mixer: switchMixerType(spec.d_model, mType),
                              ffn: switchFfnType(spec.d_model, "dense"),
                            };
                            const stages = spec.stages.map((s, i) =>
                              i === idx ? { ...s, blocks: [...s.blocks, newBlock] } : s,
                            );
                            onChange({ ...spec, stages });
                            onSelect({
                              kind: "block",
                              stageIdx: idx,
                              blockIdx: stage.blocks.length,
                            });
                          }}
                          className="flex items-center justify-center gap-1 rounded border border-slate-700 bg-slate-900 py-1.5 font-mono text-[10px] uppercase text-slate-200 hover:border-cyan-500/60 hover:text-cyan-300"
                        >
                          <Plus className="h-3 w-3" />
                          {mType}
                        </button>
                      ))}
                    </div>
                  </div>
                </>
              );
            })()}
          </div>
        )}

        {/* Block Inspector */}
        {selected.kind === "block" &&
          spec.stages[selected.stageIdx]?.blocks[selected.blockIdx] && (() => {
            const { stageIdx, blockIdx } = selected;
            const stage = spec.stages[stageIdx];
            const block = stage.blocks[blockIdx];
            const mixer = block.mixer;
            const ffn = block.ffn;

            return (
              <div className="space-y-3.5">
                <div className="flex items-end gap-2">
                  <NonEmptyTextInput
                    label="Block Name"
                    value={block.name}
                    onChange={(nextName) =>
                      updateBlock(stageIdx, blockIdx, { ...block, name: nextName })
                    }
                  />
                  {stage.blocks.length > 1 && (
                    <button
                      type="button"
                      onClick={() => {
                        const stages = spec.stages.map((s, i) =>
                          i === stageIdx
                            ? { ...s, blocks: s.blocks.filter((_, bi) => bi !== blockIdx) }
                            : s,
                        );
                        onChange({ ...spec, stages });
                        onSelect({ kind: "stage", stageIdx });
                      }}
                      title="Remove block from cycle"
                      className="flex h-[30px] items-center justify-center rounded-md border border-rose-500/40 bg-rose-500/10 px-2 text-rose-300 hover:bg-rose-500/20"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>

                {/* Norm Position + Norm */}
                <div className="grid grid-cols-2 gap-1.5">
                  {(["pre", "post"] as const).map((pos) => (
                    <button
                      key={pos}
                      type="button"
                      onClick={() => updateBlock(stageIdx, blockIdx, { ...block, norm_position: pos })}
                      className={`rounded-md border py-1 text-xs font-medium transition ${
                        block.norm_position === pos
                          ? "border-cyan-500/60 bg-cyan-500/15 text-cyan-200"
                          : "border-slate-800 bg-slate-900/50 text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      {pos === "pre" ? "Pre-Norm" : "Post-Norm"}
                    </button>
                  ))}
                </div>

                <NormEditor
                  title="Block Normalization"
                  norm={block.norm}
                  onChange={(norm) => updateBlock(stageIdx, blockIdx, { ...block, norm })}
                />

                {/* Mixer Section */}
                <div className="space-y-2.5 rounded-lg border border-slate-800/90 bg-slate-900/40 p-2.5">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-semibold uppercase tracking-wider text-cyan-400">
                      Sequence Mixer
                    </span>
                  </div>
                  <div className="grid grid-cols-3 gap-1">
                    {(
                      [
                        { id: "attention", label: "Attention" },
                        { id: "mla", label: "MLA" },
                        { id: "ssm", label: "SSM" },
                      ] as const
                    ).map(({ id, label }) => (
                      <button
                        key={id}
                        type="button"
                        onClick={() => {
                          if (mixer.type !== id) {
                            updateBlock(stageIdx, blockIdx, {
                              ...block,
                              mixer: switchMixerType(spec.d_model, id),
                            });
                          }
                        }}
                        className={`rounded border py-1 font-mono text-[11px] transition ${
                          mixer.type === id
                            ? "border-cyan-400/70 bg-cyan-500/15 text-cyan-200"
                            : "border-slate-800 bg-slate-950 text-slate-400 hover:text-slate-200"
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>

                  {mixer.type === "attention" && (
                    <div className="space-y-2">
                      <div className="grid grid-cols-2 gap-2">
                        <NumberInput
                          label="n_heads"
                          value={mixer.n_heads}
                          onChange={(v) =>
                            updateBlock(stageIdx, blockIdx, {
                              ...block,
                              mixer: { ...mixer, n_heads: Math.round(v) },
                            })
                          }
                        />
                        <NumberInput
                          label="n_kv_heads"
                          value={mixer.n_kv_heads}
                          onChange={(v) =>
                            updateBlock(stageIdx, blockIdx, {
                              ...block,
                              mixer: { ...mixer, n_kv_heads: Math.round(v) },
                            })
                          }
                        />
                      </div>
                      <div className="grid grid-cols-2 gap-2">
                        <NumberInput
                          label="head_dim"
                          value={mixer.head_dim ?? Math.floor(spec.d_model / mixer.n_heads)}
                          step={8}
                          onChange={(v) =>
                            updateBlock(stageIdx, blockIdx, {
                              ...block,
                              mixer: { ...mixer, head_dim: Math.round(v) },
                            })
                          }
                        />
                        <label className="block">
                          <span className="mb-1 block text-[11px] text-slate-400">
                            sliding_window
                          </span>
                          <input
                            type="number"
                            min={0}
                            step={256}
                            placeholder="None"
                            value={mixer.sliding_window ?? ""}
                            onChange={(e) => {
                              const raw = e.target.value.trim();
                              updateBlock(stageIdx, blockIdx, {
                                ...block,
                                mixer: {
                                  ...mixer,
                                  sliding_window: raw === "" || Number(raw) <= 0 ? null : Number(raw),
                                },
                              });
                            }}
                            className="w-full rounded-md border border-slate-800 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-slate-100 outline-none focus:border-cyan-500"
                          />
                        </label>
                      </div>
                      <ToggleRow
                        label="QK-Norm (RMSNorm)"
                        checked={mixer.qk_norm}
                        onChange={(v) =>
                          updateBlock(stageIdx, blockIdx, {
                            ...block,
                            mixer: { ...mixer, qk_norm: v },
                          })
                        }
                      />
                      <ToggleRow
                        label="QKV/O Projection Bias"
                        checked={mixer.bias}
                        onChange={(v) =>
                          updateBlock(stageIdx, blockIdx, {
                            ...block,
                            mixer: { ...mixer, bias: v },
                          })
                        }
                      />
                      <NumberInput
                        label="attention dropout"
                        value={mixer.dropout}
                        min={0}
                        max={0.9}
                        step={0.05}
                        onChange={(v) =>
                          updateBlock(stageIdx, blockIdx, {
                            ...block,
                            mixer: { ...mixer, dropout: v },
                          })
                        }
                      />
                    </div>
                  )}

                  {mixer.type === "mla" && (
                    <div className="space-y-2">
                      <div className="grid grid-cols-2 gap-2">
                        <NumberInput
                          label="n_heads"
                          value={mixer.n_heads}
                          onChange={(v) =>
                            updateBlock(stageIdx, blockIdx, {
                              ...block,
                              mixer: { ...mixer, n_heads: Math.round(v) },
                            })
                          }
                        />
                        <NumberInput
                          label="kv_lora_rank"
                          value={mixer.kv_lora_rank}
                          step={32}
                          onChange={(v) =>
                            updateBlock(stageIdx, blockIdx, {
                              ...block,
                              mixer: { ...mixer, kv_lora_rank: Math.round(v) },
                            })
                          }
                        />
                      </div>
                      <div className="grid grid-cols-2 gap-2">
                        <label className="block">
                          <span className="mb-1 block text-[11px] text-slate-400">q_lora_rank</span>
                          <input
                            type="number"
                            min={0}
                            step={32}
                            placeholder="None"
                            value={mixer.q_lora_rank ?? ""}
                            onChange={(e) => {
                              const raw = e.target.value.trim();
                              updateBlock(stageIdx, blockIdx, {
                                ...block,
                                mixer: {
                                  ...mixer,
                                  q_lora_rank: raw === "" || Number(raw) <= 0 ? null : Number(raw),
                                },
                              });
                            }}
                            className="w-full rounded-md border border-slate-800 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-slate-100 outline-none focus:border-cyan-500"
                          />
                        </label>
                        <NumberInput
                          label="v_head_dim"
                          value={mixer.v_head_dim}
                          step={8}
                          onChange={(v) =>
                            updateBlock(stageIdx, blockIdx, {
                              ...block,
                              mixer: { ...mixer, v_head_dim: Math.round(v) },
                            })
                          }
                        />
                      </div>
                      <div className="grid grid-cols-2 gap-2">
                        <NumberInput
                          label="qk_nope_dim"
                          value={mixer.qk_nope_head_dim}
                          step={8}
                          onChange={(v) =>
                            updateBlock(stageIdx, blockIdx, {
                              ...block,
                              mixer: { ...mixer, qk_nope_head_dim: Math.round(v) },
                            })
                          }
                        />
                        <NumberInput
                          label="qk_rope_dim"
                          value={mixer.qk_rope_head_dim}
                          step={2}
                          onChange={(v) =>
                            updateBlock(stageIdx, blockIdx, {
                              ...block,
                              mixer: { ...mixer, qk_rope_head_dim: Math.round(v) },
                            })
                          }
                        />
                      </div>
                      <NumberInput
                        label="attention dropout"
                        value={mixer.dropout}
                        min={0}
                        max={0.9}
                        step={0.05}
                        onChange={(v) =>
                          updateBlock(stageIdx, blockIdx, {
                            ...block,
                            mixer: { ...mixer, dropout: v },
                          })
                        }
                      />
                    </div>
                  )}

                  {mixer.type === "ssm" && (
                    <div className="grid grid-cols-2 gap-2">
                      <NumberInput
                        label="expand"
                        value={mixer.expand}
                        onChange={(v) =>
                          updateBlock(stageIdx, blockIdx, {
                            ...block,
                            mixer: { ...mixer, expand: Math.round(v) },
                          })
                        }
                      />
                      <NumberInput
                        label="d_state"
                        value={mixer.d_state}
                        step={8}
                        onChange={(v) =>
                          updateBlock(stageIdx, blockIdx, {
                            ...block,
                            mixer: { ...mixer, d_state: Math.round(v) },
                          })
                        }
                      />
                      <NumberInput
                        label="d_conv"
                        value={mixer.d_conv}
                        onChange={(v) =>
                          updateBlock(stageIdx, blockIdx, {
                            ...block,
                            mixer: { ...mixer, d_conv: Math.round(v) },
                          })
                        }
                      />
                    </div>
                  )}
                </div>

                {/* FFN Section */}
                <div className="space-y-2.5 rounded-lg border border-slate-800/90 bg-slate-900/40 p-2.5">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-amber-400">
                    Feed-Forward Network
                  </div>
                  <div className="grid grid-cols-2 gap-1">
                    {(["dense", "moe"] as const).map((fType) => (
                      <button
                        key={fType}
                        type="button"
                        onClick={() => {
                          if (ffn.type !== fType) {
                            updateBlock(stageIdx, blockIdx, {
                              ...block,
                              ffn: switchFfnType(spec.d_model, fType),
                            });
                          }
                        }}
                        className={`rounded border py-1 font-mono text-[11px] uppercase transition ${
                          ffn.type === fType
                            ? "border-amber-400/70 bg-amber-500/15 text-amber-200"
                            : "border-slate-800 bg-slate-950 text-slate-400 hover:text-slate-200"
                        }`}
                      >
                        {fType}
                      </button>
                    ))}
                  </div>

                  <div className="grid grid-cols-2 gap-2">
                    <label className="block">
                      <span className="mb-1 block text-[11px] text-slate-400">Activation</span>
                      <select
                        value={ffn.activation}
                        onChange={(e) =>
                          updateBlock(stageIdx, blockIdx, {
                            ...block,
                            ffn: { ...ffn, activation: e.target.value as ActivationType },
                          })
                        }
                        className="w-full rounded-md border border-slate-800 bg-slate-950 px-2 py-1.5 text-xs text-slate-100 outline-none focus:border-cyan-500"
                      >
                        <option value="swiglu">SwiGLU</option>
                        <option value="geglu">GeGLU</option>
                        <option value="geglu_tanh">GeGLU (tanh)</option>
                        <option value="gelu">GELU</option>
                        <option value="gelu_tanh">GELU (tanh)</option>
                        <option value="silu">SiLU</option>
                        <option value="relu">ReLU</option>
                      </select>
                    </label>
                    <NumberInput
                      label="intermediate"
                      value={ffn.intermediate_size}
                      step={128}
                      onChange={(v) =>
                        updateBlock(stageIdx, blockIdx, {
                          ...block,
                          ffn: { ...ffn, intermediate_size: Math.round(v) },
                        })
                      }
                    />
                  </div>

                  {ffn.type === "moe" && (
                    <div className="grid grid-cols-3 gap-2">
                      <NumberInput
                        label="experts"
                        value={ffn.num_experts}
                        onChange={(v) =>
                          updateBlock(stageIdx, blockIdx, {
                            ...block,
                            ffn: { ...ffn, num_experts: Math.round(v) },
                          })
                        }
                      />
                      <NumberInput
                        label="top_k"
                        value={ffn.top_k}
                        onChange={(v) =>
                          updateBlock(stageIdx, blockIdx, {
                            ...block,
                            ffn: { ...ffn, top_k: Math.round(v) },
                          })
                        }
                      />
                      <NumberInput
                        label="shared"
                        value={ffn.num_shared_experts}
                        min={0}
                        onChange={(v) =>
                          updateBlock(stageIdx, blockIdx, {
                            ...block,
                            ffn: { ...ffn, num_shared_experts: Math.round(v) },
                          })
                        }
                      />
                    </div>
                  )}

                  <ToggleRow
                    label="FFN Linear Bias"
                    checked={ffn.bias}
                    onChange={(v) =>
                      updateBlock(stageIdx, blockIdx, { ...block, ffn: { ...ffn, bias: v } })
                    }
                  />
                </div>
              </div>
            );
          })()}
      </div>
    </aside>
  );
}
