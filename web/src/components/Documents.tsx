import { useEffect, useRef, useState } from "react";
import { toast } from "sonner";

import { ApiError, type Document } from "../api";
import { useDocuments, useUpload } from "../hooks";

const LABEL: Record<Document["status"], string> = {
  processing: "Processing",
  ready: "Ready",
  failed: "Failed",
};

const DOT: Record<Document["status"], string> = {
  processing: "bg-flare-400 animate-pulse",
  ready: "bg-emerald-400",
  failed: "bg-red-400",
};

export default function Documents({
  conversationId,
}: {
  conversationId: string;
}) {
  const documents = useDocuments(conversationId);
  const upload = useUpload(conversationId);
  const input = useRef<HTMLInputElement>(null);
  const [open, setOpen] = useState(false);

  const rows = documents.data ?? [];
  const working = rows.filter((d) => d.status === "processing").length;

  /**
   * Announce the end of an ingest, once.
   *
   * The panel already shows the status, but it is a dropdown nobody has
   * open while they wait -- and a document that failed after a minute of
   * processing is exactly the thing a person needs told rather than left
   * to discover. Previous statuses are kept in a ref so only a real
   * transition speaks, not every poll.
   */
  const seen = useRef(new Map<string, Document["status"]>());
  useEffect(() => {
    for (const doc of rows) {
      const before = seen.current.get(doc.id);
      seen.current.set(doc.id, doc.status);
      if (before !== "processing" || doc.status === "processing") continue;

      if (doc.status === "ready") {
        toast.success(`${doc.filename} is ready`, {
          description: `${doc.chunk_count} passages indexed${
            doc.page_count ? ` from ${doc.page_count} pages` : ""
          }. You can ask about it now.`,
        });
      } else {
        toast.error(`${doc.filename} could not be processed`, {
          description: doc.error || "Try uploading it again.",
          duration: 10_000,
        });
      }
    }
  }, [rows]);

  // Each chat has its own documents, so the memory of what was already
  // announced must not follow you into another conversation.
  useEffect(() => {
    seen.current.clear();
  }, [conversationId]);

  const choose = async (file: File | undefined) => {
    if (!file) return;
    try {
      await upload.mutateAsync(file);
      toast.success(`${file.name} uploaded`, {
        description: "Extracting and indexing it now.",
      });
      setOpen(true);
    } catch (error) {
      if (error instanceof ApiError && error.status === 409) {
        // Not a failure: the document they wanted is already here. Said
        // plainly rather than in red, and the panel is opened so they can
        // see it sitting there.
        toast.info("That file is already in this chat", {
          description: `${file.name} was uploaded before. Open the document list to see it.`,
        });
        setOpen(true);
      } else {
        toast.error("Upload failed", {
          description:
            error instanceof Error ? error.message : "Please try again.",
          duration: 10_000,
        });
      }
    } finally {
      if (input.current) input.current.value = "";
    }
  };

  return (
    <div className="relative">
      <input
        ref={input}
        type="file"
        accept=".pdf,.txt,.md"
        className="hidden"
        onChange={(event) => void choose(event.target.files?.[0])}
      />

      <div className="flex items-center gap-1.5">
        <button
          type="button"
          onClick={() => input.current?.click()}
          disabled={upload.isPending}
          className="flex items-center gap-1.5 rounded-lg border border-ink-700 px-2.5 py-1.5 text-[12px] text-ink-200 transition hover:border-ink-600 hover:bg-ink-800 focus-visible:ring-2 focus-visible:ring-flare-500 focus-visible:outline-none disabled:opacity-50"
        >
          <svg viewBox="0 0 24 24" className="size-3.5" aria-hidden="true">
            <path
              d="M12 16V4m0 0L8 8m4-4 4 4M5 18v1a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-1"
              stroke="currentColor"
              strokeWidth="1.7"
              strokeLinecap="round"
              strokeLinejoin="round"
              fill="none"
            />
          </svg>
          {upload.isPending ? "Uploading…" : "Upload"}
        </button>

        {rows.length > 0 && (
          <button
            type="button"
            onClick={() => setOpen((v) => !v)}
            aria-expanded={open}
            className="flex items-center gap-1.5 rounded-lg px-2 py-1.5 text-[12px] text-ink-300 transition hover:bg-ink-800 focus-visible:ring-2 focus-visible:ring-flare-500 focus-visible:outline-none"
          >
            <span
              className={`size-1.5 rounded-full ${
                working ? DOT.processing : DOT.ready
              }`}
              aria-hidden="true"
            />
            {rows.length} {rows.length === 1 ? "document" : "documents"}
            {working > 0 && ` · ${working} processing`}
          </button>
        )}
      </div>

      {open && rows.length > 0 && (
        <ul className="rise absolute right-0 z-10 mt-1.5 w-80 space-y-1 rounded-xl border border-ink-700 bg-ink-850 p-1.5 shadow-xl">
          {rows.map((doc) => (
            <li key={doc.id} className="rounded-lg px-2.5 py-2">
              <div className="flex items-baseline justify-between gap-3">
                <span className="truncate text-[12.5px] text-ink-100">
                  {doc.filename}
                </span>
                <span className="flex shrink-0 items-center gap-1.5 text-[11px] text-ink-400">
                  <span
                    className={`size-1.5 rounded-full ${DOT[doc.status]}`}
                    aria-hidden="true"
                  />
                  {LABEL[doc.status]}
                </span>
              </div>
              {doc.status === "ready" && (
                <p className="mt-0.5 text-[11px] text-ink-400">
                  {doc.page_count ? `${doc.page_count} pages · ` : ""}
                  {doc.chunk_count} passages indexed
                </p>
              )}
              {doc.status === "failed" && doc.error && (
                <p className="mt-0.5 text-[11px] text-red-300">{doc.error}</p>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
