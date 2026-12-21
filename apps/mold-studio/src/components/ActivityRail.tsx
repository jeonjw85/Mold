import {
  Activity,
  BarChart3,
  Code2,
  FileJson,
  Filter,
  Layers,
  Scissors,
  SlidersHorizontal,
  Terminal,
} from "lucide-react";

export type WorkspaceTab =
  | "composer"
  | "code"
  | "json"
  | "curator"
  | "tokenizer"
  | "train"
  | "posttrain"
  | "eval"
  | "playground";

interface ActivityRailProps {
  activeTab: WorkspaceTab;
  onTabChange: (tab: WorkspaceTab) => void;
}

const GROUPS = [
  {
    title: "Design",
    items: [
      { id: "composer" as const, label: "Compose", icon: Layers },
      { id: "code" as const, label: "PyTorch", icon: Code2 },
      { id: "json" as const, label: "JSON", icon: FileJson },
    ],
  },
  {
    title: "Data",
    items: [
      { id: "curator" as const, label: "Curator", icon: Filter },
      { id: "tokenizer" as const, label: "Tokens", icon: Scissors },
    ],
  },
  {
    title: "Train",
    items: [
      { id: "train" as const, label: "Pretrain", icon: Activity },
      { id: "posttrain" as const, label: "Post-FT", icon: SlidersHorizontal },
    ],
  },
  {
    title: "Verify",
    items: [
      { id: "eval" as const, label: "Eval", icon: BarChart3 },
      { id: "playground" as const, label: "Play", icon: Terminal },
    ],
  },
];

export function ActivityRail({ activeTab, onTabChange }: ActivityRailProps) {
  return (
    <nav
      aria-label="Workspace Navigation"
      className="flex h-full w-16 shrink-0 flex-col items-center gap-3 overflow-y-auto border-r border-slate-800/90 bg-[#0b0e14] py-2.5"
    >
      {GROUPS.map((group, gIdx) => (
        <div key={group.title} className="flex w-full flex-col items-center gap-1 px-1">
          {gIdx > 0 && <div className="mb-1 h-px w-8 bg-slate-800/90" />}
          <span className="text-[8px] font-semibold uppercase tracking-widest text-slate-600">
            {group.title}
          </span>
          {group.items.map(({ id, label, icon: Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => onTabChange(id)}
                title={label}
                className={`relative flex w-full flex-col items-center gap-0.5 rounded-lg py-1.5 transition ${
                  active
                    ? "bg-slate-800/90 text-cyan-300"
                    : "text-slate-500 hover:bg-slate-900 hover:text-slate-200"
                }`}
              >
                {active && (
                  <span className="absolute left-0 top-2 bottom-2 w-0.5 rounded-r bg-cyan-400" />
                )}
                <Icon className="h-4 w-4" />
                <span className="text-[9px] font-medium leading-none">{label}</span>
              </button>
            );
          })}
        </div>
      ))}
    </nav>
  );
}
