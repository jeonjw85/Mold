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
import { useI18n } from "../i18n";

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
  const { t } = useI18n();
  return (
    <nav
      aria-label={t("Workspace Navigation")}
      className="flex h-full w-16 shrink-0 flex-col items-center gap-3 overflow-y-auto border-r border-zinc-800/90 bg-[#10120f] py-2.5"
    >
      {GROUPS.map((group, gIdx) => (
        <div key={group.title} className="flex w-full flex-col items-center gap-1 px-1">
          {gIdx > 0 && <div className="mb-1 h-px w-8 bg-zinc-800/90" />}
          <span className="text-[10px] font-semibold text-zinc-600">
            {t(group.title)}
          </span>
          {group.items.map(({ id, label, icon: Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => onTabChange(id)}
                title={t(label)}
                className={`relative flex w-full flex-col items-center gap-0.5 rounded-lg py-1.5 transition ${
                  active
                    ? "bg-zinc-800/90 text-[#a8cbe6]"
                    : "text-zinc-500 hover:bg-zinc-900 hover:text-zinc-200"
                }`}
              >
                {active && (
                  <span className="absolute left-0 top-2 bottom-2 w-0.5 rounded-r bg-[#6fa8d1]" />
                )}
                <Icon className="h-4 w-4" />
                <span className="text-[11px] font-medium leading-none">{t(label)}</span>
              </button>
            );
          })}
        </div>
      ))}
    </nav>
  );
}
