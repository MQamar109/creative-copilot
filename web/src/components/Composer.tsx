import { useEffect, useRef, useState } from "react";

export default function Composer({
  onSend,
  busy,
}: {
  onSend: (text: string) => void;
  busy: boolean;
}) {
  const [text, setText] = useState("");
  const box = useRef<HTMLTextAreaElement>(null);

  // Grow with the content up to a ceiling, rather than scrolling a
  // three-line box. A question about five ads is longer than one line.
  useEffect(() => {
    const node = box.current;
    if (!node) return;
    node.style.height = "auto";
    node.style.height = `${Math.min(node.scrollHeight, 200)}px`;
  }, [text]);

  const submit = () => {
    const message = text.trim();
    if (!message || busy) return;
    onSend(message);
    setText("");
  };

  return (
    <div className="border-t border-ink-800 bg-ink-900/60 px-4 py-3">
      <div className="mx-auto flex max-w-3xl items-end gap-2 rounded-2xl border border-ink-700 bg-ink-850 p-2 transition focus-within:border-ink-600">
        <textarea
          ref={box}
          rows={1}
          value={text}
          placeholder="Ask about your ads, or about an uploaded document…"
          onChange={(event) => setText(event.target.value)}
          onKeyDown={(event) => {
            // Enter sends, Shift+Enter makes a new line. IME composition
            // also fires Enter, so a composing keystroke must not send.
            if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault();
              submit();
            }
          }}
          className="max-h-50 min-h-9 flex-1 resize-none bg-transparent px-2 py-1.5 text-[14px] leading-relaxed text-ink-100 placeholder:text-ink-400 focus:outline-none"
        />
        <button
          type="button"
          onClick={submit}
          disabled={busy || !text.trim()}
          aria-label="Send message"
          className="grid size-9 shrink-0 place-items-center rounded-xl bg-flare-500 text-ink-950 transition hover:bg-flare-400 focus-visible:ring-2 focus-visible:ring-flare-300 focus-visible:outline-none disabled:bg-ink-700 disabled:text-ink-400"
        >
          {busy ? (
            <svg viewBox="0 0 24 24" className="size-4 animate-spin" aria-hidden="true">
              <circle
                cx="12"
                cy="12"
                r="9"
                stroke="currentColor"
                strokeWidth="2.5"
                strokeLinecap="round"
                strokeDasharray="44"
                strokeDashoffset="14"
                fill="none"
              />
            </svg>
          ) : (
            <svg viewBox="0 0 24 24" className="size-4" aria-hidden="true">
              <path
                d="M12 19V5m0 0-6 6m6-6 6 6"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
                fill="none"
              />
            </svg>
          )}
        </button>
      </div>
      <p className="mx-auto mt-1.5 max-w-3xl px-1 text-[11px] text-ink-400">
        Enter sends · Shift+Enter for a new line. Figures come from SQL
        against the ads table, never from the model's memory.
      </p>
    </div>
  );
}
