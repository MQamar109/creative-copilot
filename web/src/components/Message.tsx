import { useState } from "react";

import type { HistoryMessage } from "../api";
import { renderAnswer } from "../markdown";

/** Friendly names for the six tools, so the trace reads as English. */
const TOOL_LABEL: Record<string, string> = {
  top_ads_by_metric: "ranked ads",
  metrics_for_ads: "looked up specific ads",
  aggregate_metrics: "aggregated totals",
  search_ads: "filtered ads",
  run_ads_query: "ran a SQL query",
  search_documents: "searched documents",
};

export function UserMessage({ text }: { text: string }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[85%] rounded-2xl rounded-br-md bg-ink-800 px-3.5 py-2.5 text-[14px] leading-relaxed whitespace-pre-wrap text-ink-100">
        {text}
      </div>
    </div>
  );
}

/**
 * One assistant turn, with the tools it ran shown above the answer.
 *
 * The tool list is not decoration. The whole claim of this system is that
 * figures come from the database rather than the model's memory, and this
 * row is where a reader sees that claim being kept.
 */
export function AssistantMessage({
  text,
  tools,
  trace,
}: {
  text: string;
  tools: string[];
  trace: Extract<HistoryMessage, { role: "tool" }>[];
}) {
  const [showTrace, setShowTrace] = useState(false);

  return (
    <div className="rise space-y-2">
      {tools.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5">
          {tools.map((tool, index) => (
            <span
              key={`${tool}-${index}`}
              className="inline-flex items-center gap-1.5 rounded-md border border-ink-700 bg-ink-850 px-2 py-0.5 text-[11px] text-ink-300"
            >
              <span
                className="size-1 rounded-full bg-flare-400"
                aria-hidden="true"
              />
              <span className="font-mono text-[10.5px] text-ink-200">
                {tool}
              </span>
              {TOOL_LABEL[tool] && (
                <span className="text-ink-400">{TOOL_LABEL[tool]}</span>
              )}
            </span>
          ))}

          {trace.length > 0 && (
            <button
              type="button"
              onClick={() => setShowTrace((v) => !v)}
              aria-expanded={showTrace}
              className="rounded-md px-1.5 py-0.5 text-[11px] text-ink-400 underline decoration-ink-600 underline-offset-2 transition hover:text-ink-200 focus-visible:ring-2 focus-visible:ring-flare-500 focus-visible:outline-none"
            >
              {showTrace ? "hide what came back" : "what came back"}
            </button>
          )}
        </div>
      )}

      {showTrace && (
        <div className="space-y-1.5 rounded-xl border border-ink-700 bg-ink-900 p-2.5">
          {trace.map((result, index) => (
            <details key={index} className="group">
              <summary className="cursor-pointer font-mono text-[11px] text-ink-300 marker:text-ink-600 hover:text-ink-100">
                {result.name}
              </summary>
              <pre className="mt-1.5 max-h-56 overflow-auto rounded-lg bg-ink-950 p-2.5 font-mono text-[10.5px] leading-relaxed whitespace-pre-wrap text-ink-300">
                {result.content}
              </pre>
            </details>
          ))}
        </div>
      )}

      {text && (
        <div
          className="answer text-[14px] leading-relaxed text-ink-200"
          // Safe by construction: renderAnswer escapes every character of
          // model output before inserting any tag. See src/markdown.ts.
          dangerouslySetInnerHTML={{ __html: renderAnswer(text) }}
        />
      )}
    </div>
  );
}
