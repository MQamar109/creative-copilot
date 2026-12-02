import { useEffect, useMemo, useRef } from "react";

import type { HistoryMessage } from "../api";
import { useConversations, useHistory, useSendMessage } from "../hooks";
import Composer from "./Composer";
import Documents from "./Documents";
import { AssistantMessage, UserMessage } from "./Message";

type ToolMessage = Extract<HistoryMessage, { role: "tool" }>;

type Item =
  | { kind: "user"; text: string }
  | { kind: "assistant"; text: string; tools: string[]; trace: ToolMessage[] };

/**
 * Fold the raw history into what a reader should see.
 *
 * The checkpointer stores a turn the way the model worked through it: an
 * assistant message carrying tool calls but no prose, then one message per
 * tool result, then the assistant message with the answer. Shown literally
 * that is four bubbles for one reply. Here the calls and their results are
 * collected onto the answer they produced.
 */
function fold(messages: HistoryMessage[]): Item[] {
  const items: Item[] = [];
  let tools: string[] = [];
  let trace: ToolMessage[] = [];

  for (const message of messages) {
    if (message.role === "user") {
      items.push({ kind: "user", text: message.content });
      continue;
    }

    if (message.role === "tool") {
      trace.push(message);
      continue;
    }

    tools = [...tools, ...(message.tool_calls ?? [])];
    if (message.content) {
      items.push({ kind: "assistant", text: message.content, tools, trace });
      tools = [];
      trace = [];
    }
  }

  // A turn that ended without prose (it was cut off, or it only called
  // tools) still has something to show rather than vanishing.
  if (tools.length || trace.length) {
    items.push({ kind: "assistant", text: "", tools, trace });
  }

  return items;
}

const SUGGESTIONS = [
  "What are my top 3 ads by ROAS?",
  "Which campaign has the best ROAS?",
  "Do the hooks of my five highest-CTR ads follow the brand guide?",
];

export default function ChatPanel({
  conversationId,
  onNew,
  onOpenMenu,
}: {
  conversationId: string | null;
  onNew: () => void;
  onOpenMenu: () => void;
}) {
  const history = useHistory(conversationId);
  const send = useSendMessage(conversationId);
  const conversations = useConversations();
  const scroller = useRef<HTMLDivElement>(null);

  const items = useMemo(
    () => fold(history.data?.messages ?? []),
    [history.data],
  );

  const title =
    conversations.data?.find((c) => c.id === conversationId)?.title ?? "";

  // Follow the conversation as it grows, including while a reply is in
  // flight, so the "thinking" row is never just off the bottom edge.
  useEffect(() => {
    const node = scroller.current;
    if (node) node.scrollTop = node.scrollHeight;
  }, [items.length, send.isPending]);

  // Mutation state is per hook, not per chat, so without this the header
  // would keep showing the cost of a turn taken in a different
  // conversation -- and an error from one chat would follow you to another.
  const reset = send.reset;
  useEffect(() => reset(), [conversationId, reset]);

  if (!conversationId) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-4 px-6 text-center">
        <h2 className="text-lg font-medium text-ink-100">
          Ask about your ad performance
        </h2>
        <p className="max-w-sm text-[13.5px] leading-relaxed text-ink-400">
          Every figure is calculated in SQL against your ads table. Upload a
          brand guide and it will quote the page it came from.
        </p>
        <button
          type="button"
          onClick={onNew}
          className="rounded-lg bg-flare-500 px-4 py-2 text-[13px] font-medium text-ink-950 transition hover:bg-flare-400 focus-visible:ring-2 focus-visible:ring-flare-300 focus-visible:outline-none"
        >
          Start a chat
        </button>
      </div>
    );
  }

  return (
    <>
      <header className="flex items-center gap-3 border-b border-ink-800 px-4 py-3">
        <button
          type="button"
          onClick={onOpenMenu}
          aria-label="Open the chat list"
          className="grid size-8 shrink-0 place-items-center rounded-lg text-ink-300 transition hover:bg-ink-800 focus-visible:ring-2 focus-visible:ring-flare-500 focus-visible:outline-none md:hidden"
        >
          <svg viewBox="0 0 24 24" className="size-4.5" aria-hidden="true">
            <path
              d="M4 7h16M4 12h16M4 17h16"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
              fill="none"
            />
          </svg>
        </button>

        <h2 className="min-w-0 flex-1 truncate text-[13.5px] font-medium text-ink-100">
          {title || "New conversation"}
        </h2>

        {send.data && (
          <span className="hidden shrink-0 font-mono text-[11px] text-ink-400 sm:block">
            last turn ${send.data.cost_usd.toFixed(6)} · session $
            {send.data.spend_to_date_usd.toFixed(4)}
          </span>
        )}

        <Documents conversationId={conversationId} />
      </header>

      <div ref={scroller} className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-3xl space-y-5 px-4 py-6">
          {history.isPending && (
            <p className="text-[13px] text-ink-400">Loading the chat…</p>
          )}

          {history.isError && (
            <p className="rounded-lg border border-red-500/30 bg-red-500/5 px-3 py-2 text-[13px] text-red-300">
              {history.error.message}
            </p>
          )}

          {history.isSuccess && items.length === 0 && (
            <div className="space-y-3 pt-6">
              <p className="text-[13.5px] text-ink-300">
                Ask anything about the 36 seeded ads, or upload a brand guide
                and ask whether your hooks follow it.
              </p>
              <div className="flex flex-wrap gap-2">
                {SUGGESTIONS.map((question) => (
                  <button
                    key={question}
                    type="button"
                    onClick={() => send.mutate(question)}
                    disabled={send.isPending}
                    className="rounded-full border border-ink-700 px-3 py-1.5 text-left text-[12.5px] text-ink-200 transition hover:border-ink-600 hover:bg-ink-850 focus-visible:ring-2 focus-visible:ring-flare-500 focus-visible:outline-none disabled:opacity-50"
                  >
                    {question}
                  </button>
                ))}
              </div>
            </div>
          )}

          {items.map((item, index) =>
            item.kind === "user" ? (
              <UserMessage key={index} text={item.text} />
            ) : (
              <AssistantMessage
                key={index}
                text={item.text}
                tools={item.tools}
                trace={item.trace}
              />
            ),
          )}

          {send.isPending && (
            <p className="flex items-center gap-2 text-[13px] text-ink-400">
              <span className="flex gap-1" aria-hidden="true">
                <span className="size-1.5 animate-bounce rounded-full bg-flare-400 [animation-delay:-200ms]" />
                <span className="size-1.5 animate-bounce rounded-full bg-flare-400 [animation-delay:-100ms]" />
                <span className="size-1.5 animate-bounce rounded-full bg-flare-400" />
              </span>
              Querying and reading
            </p>
          )}

          {send.isError && (
            <p className="rounded-lg border border-red-500/30 bg-red-500/5 px-3 py-2 text-[13px] leading-relaxed text-red-300">
              {send.error.message}
            </p>
          )}
        </div>
      </div>

      <Composer
        onSend={(text) => send.mutate(text)}
        busy={send.isPending}
      />
    </>
  );
}
