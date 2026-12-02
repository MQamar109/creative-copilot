import type { UseQueryResult } from "@tanstack/react-query";

import type { Conversation } from "../api";
import { useHealth } from "../hooks";

type Props = {
  conversations: UseQueryResult<Conversation[], Error>;
  active: string | null;
  onSelect: (id: string) => void;
  onNew: () => void;
  creating: boolean;
};

function when(iso: string): string {
  const then = new Date(iso).getTime();
  const minutes = Math.round((Date.now() - then) / 60_000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.round(hours / 24);
  return days < 7 ? `${days}d ago` : new Date(iso).toLocaleDateString();
}

export default function Sidebar({
  conversations,
  active,
  onSelect,
  onNew,
  creating,
}: Props) {
  const health = useHealth();
  const rows = conversations.data ?? [];

  return (
    <aside className="flex h-full w-72 flex-col border-r border-ink-800 bg-ink-900">
      <div className="flex items-center gap-2.5 px-4 pt-5 pb-4">
        <span className="grid size-7 shrink-0 place-items-center rounded-md bg-flare-500/15 text-flare-400">
          <svg viewBox="0 0 24 24" className="size-4" aria-hidden="true">
            <path
              d="M12 3v4M12 17v4M3 12h4M17 12h4M6.3 6.3l2.8 2.8M14.9 14.9l2.8 2.8M17.7 6.3l-2.8 2.8M9.1 14.9l-2.8 2.8"
              stroke="currentColor"
              strokeWidth="1.7"
              strokeLinecap="round"
              fill="none"
            />
          </svg>
        </span>
        <div className="min-w-0">
          <h1 className="truncate text-sm font-semibold tracking-tight text-ink-100">
            Creative Copilot
          </h1>
          <p className="truncate text-[11px] text-ink-400">
            Ad performance &amp; brand guide
          </p>
        </div>
      </div>

      <div className="px-3 pb-3">
        <button
          type="button"
          onClick={onNew}
          disabled={creating}
          className="flex w-full items-center justify-center gap-2 rounded-lg border border-ink-700 bg-ink-800 px-3 py-2 text-[13px] font-medium text-ink-100 transition hover:border-ink-600 hover:bg-ink-700 focus-visible:ring-2 focus-visible:ring-flare-500 focus-visible:outline-none disabled:opacity-50"
        >
          <svg viewBox="0 0 24 24" className="size-4" aria-hidden="true">
            <path
              d="M12 5v14M5 12h14"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
              fill="none"
            />
          </svg>
          {creating ? "Starting…" : "New chat"}
        </button>
      </div>

      <nav className="min-h-0 flex-1 overflow-y-auto px-2 pb-2">
        <p className="px-2 pt-1 pb-2 text-[10px] font-semibold tracking-[0.08em] text-ink-400 uppercase">
          Chats
        </p>

        {conversations.isPending && (
          <p className="px-2 text-[13px] text-ink-400">Loading…</p>
        )}

        {conversations.isError && (
          <p className="px-2 text-[13px] text-red-300">
            {conversations.error.message}
          </p>
        )}

        {conversations.isSuccess && rows.length === 0 && (
          <p className="px-2 text-[13px] leading-relaxed text-ink-400">
            No chats yet. Start one to ask about your ads.
          </p>
        )}

        <ul className="space-y-0.5">
          {rows.map((chat) => {
            const selected = chat.id === active;
            return (
              <li key={chat.id}>
                <button
                  type="button"
                  onClick={() => onSelect(chat.id)}
                  aria-current={selected ? "true" : undefined}
                  className={`group block w-full rounded-lg px-2.5 py-2 text-left transition focus-visible:ring-2 focus-visible:ring-flare-500 focus-visible:outline-none ${
                    selected
                      ? "bg-ink-800 text-ink-100"
                      : "text-ink-200 hover:bg-ink-850"
                  }`}
                >
                  <span className="block truncate text-[13px] leading-tight">
                    {chat.title}
                  </span>
                  <span className="mt-1 flex items-center gap-1.5 text-[11px] text-ink-400">
                    {when(chat.updated_at)}
                    {chat.document_count > 0 && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span>
                          {chat.document_count}{" "}
                          {chat.document_count === 1 ? "doc" : "docs"}
                        </span>
                      </>
                    )}
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
      </nav>

      <div className="border-t border-ink-800 px-4 py-3 text-[11px] text-ink-400">
        {health.isSuccess ? (
          <dl className="space-y-1">
            <div className="flex items-center justify-between gap-2">
              <dt>Model</dt>
              <dd className="truncate font-mono text-ink-300">
                {health.data.model}
              </dd>
            </div>
            <div className="flex items-center justify-between gap-2">
              <dt>API key</dt>
              <dd
                className={
                  health.data.anthropic_key_present
                    ? "text-emerald-300"
                    : "text-amber-300"
                }
              >
                {health.data.anthropic_key_present ? "set" : "missing"}
              </dd>
            </div>
            <div className="flex items-center justify-between gap-2">
              <dt>Tracing</dt>
              <dd className={health.data.tracing ? "text-emerald-300" : ""}>
                {health.data.tracing ? "on" : "off"}
              </dd>
            </div>
          </dl>
        ) : (
          <span>{health.isError ? "Server unreachable" : "Checking…"}</span>
        )}
      </div>
    </aside>
  );
}
