/**
 * The one place that knows the API exists.
 *
 * Types are written by hand against copilot/serializers.py and
 * copilot/views.py rather than generated, because there are six endpoints
 * and a generator would be more machinery than the thing it generates.
 */

export type Conversation = {
  id: string;
  title: string;
  document_count: number;
  created_at: string;
  updated_at: string;
};

export type DocumentStatus = "processing" | "ready" | "failed";

export type Document = {
  id: string;
  conversation: string;
  filename: string;
  status: DocumentStatus;
  error: string;
  page_count: number | null;
  chunk_count: number;
  uploaded_at: string;
  processed_at: string | null;
};

/** A turn read back out of the checkpointer. */
export type HistoryMessage =
  | { role: "user"; content: string }
  | { role: "assistant"; content: string; tool_calls: string[] }
  | { role: "tool"; name: string; content: string };

export type TurnResponse = {
  conversation_id: string;
  answer: string;
  tool_calls: string[];
  sources: string[];
  model_calls: number;
  usage: {
    input_tokens: number;
    output_tokens: number;
    cache_read_tokens: number;
  };
  cost_usd: number;
  spend_to_date_usd: number;
  budget_remaining_usd: number;
};

export type Health = {
  ok: boolean;
  database: string;
  pgvector: string;
  ads?: number;
  documents?: number;
  model: string;
  anthropic_key_present: boolean;
  tracing: boolean;
  tracing_project: string;
};

/**
 * Carries the server's own message instead of a status code.
 *
 * The API answers failures in prose -- the budget ceiling, a missing API
 * key, the agent running out of tool rounds -- and those sentences were
 * written to be read by a person. Replacing them with "Request failed
 * (503)" would throw away the only useful part.
 */
export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, init);
  } catch {
    throw new ApiError(0, "Could not reach the server. Is it running?");
  }

  const body = await response.text();
  let parsed: unknown = null;
  if (body) {
    try {
      parsed = JSON.parse(body);
    } catch {
      // A proxy error page or a traceback. Not JSON, not useful to show raw.
      parsed = null;
    }
  }

  if (!response.ok) {
    const detail =
      (parsed && typeof parsed === "object" && "detail" in parsed
        ? String((parsed as { detail: unknown }).detail)
        : "") || `The server returned ${response.status}.`;
    throw new ApiError(response.status, detail);
  }

  return parsed as T;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  health: () => request<Health>("/health"),

  conversations: () => request<Conversation[]>("/conversations"),

  createConversation: (title?: string) =>
    request<Conversation>("/conversations", json({ title })),

  history: (id: string) =>
    request<{ conversation_id: string; messages: HistoryMessage[] }>(
      `/conversations/${id}/messages`,
    ),

  send: (id: string, message: string) =>
    request<TurnResponse>(`/conversations/${id}/messages`, json({ message })),

  documents: (conversationId: string) =>
    request<Document[]>(`/documents?conversation_id=${conversationId}`),

  /** Returns 202 immediately; the file is processed on a background thread. */
  upload: (conversationId: string, file: File) => {
    const form = new FormData();
    form.append("file", file);
    form.append("conversation_id", conversationId);
    return request<Document>("/documents", { method: "POST", body: form });
  },
};
