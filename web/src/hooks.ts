/**
 * React Query hooks.
 *
 * Query keys are declared in one object so an invalidation cannot miss a
 * cache by spelling its key differently -- the bug where the sidebar keeps
 * showing yesterday's title and nobody can see why.
 */

import {
  useMutation,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";

import {
  api,
  type Document,
  type HistoryMessage,
  type TurnResponse,
} from "./api";

export const keys = {
  health: ["health"] as const,
  conversations: ["conversations"] as const,
  history: (id: string) => ["history", id] as const,
  documents: (id: string) => ["documents", id] as const,
};

export function useHealth() {
  return useQuery({
    queryKey: keys.health,
    queryFn: api.health,
    // Checked once on load, not polled: it answers "is this stack usable",
    // which does not change while someone is typing.
    staleTime: Infinity,
    retry: false,
  });
}

export function useConversations() {
  return useQuery({
    queryKey: keys.conversations,
    queryFn: api.conversations,
    select: (rows) =>
      [...rows].sort((a, b) => b.updated_at.localeCompare(a.updated_at)),
  });
}

export function useHistory(conversationId: string | null) {
  return useQuery({
    queryKey: keys.history(conversationId ?? ""),
    queryFn: () => api.history(conversationId!),
    enabled: Boolean(conversationId),
  });
}

/**
 * Documents in a chat, polled only while something is still processing.
 *
 * Ingestion takes tens of seconds -- extraction is instant, embedding is
 * not -- so the status has to be watched rather than read once. Polling
 * stops the moment nothing is in flight, so an idle tab makes no requests.
 */
export function useDocuments(conversationId: string | null) {
  return useQuery({
    queryKey: keys.documents(conversationId ?? ""),
    queryFn: () => api.documents(conversationId!),
    enabled: Boolean(conversationId),
    refetchInterval: (query) => {
      const rows = query.state.data as Document[] | undefined;
      return rows?.some((d) => d.status === "processing") ? 1500 : false;
    },
  });
}

export function useCreateConversation() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (title?: string) => api.createConversation(title),
    onSuccess: () => client.invalidateQueries({ queryKey: keys.conversations }),
  });
}

export function useUpload(conversationId: string | null) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (file: File) => api.upload(conversationId!, file),
    onSuccess: () => {
      client.invalidateQueries({ queryKey: keys.documents(conversationId!) });
      // The sidebar shows a document count, so it is stale now too.
      client.invalidateQueries({ queryKey: keys.conversations });
    },
  });
}

export function useSendMessage(conversationId: string | null) {
  const client = useQueryClient();
  return useMutation<TurnResponse, Error, string>({
    mutationFn: (message: string) => api.send(conversationId!, message),

    // Show the question immediately. A turn takes several seconds -- SQL,
    // then retrieval, then a second model call -- and without this the
    // text disappears from the composer and nothing appears anywhere
    // until the whole turn lands.
    onMutate: (message) => {
      client.setQueryData<{
        conversation_id: string;
        messages: HistoryMessage[];
      }>(keys.history(conversationId!), (current) =>
        current
          ? {
              ...current,
              messages: [...current.messages, { role: "user", content: message }],
            }
          : current,
      );
    },

    // Both paths re-read from the checkpointer rather than trusting the
    // optimistic copy: on failure because the server may or may not have
    // recorded the message, on success because the answer and its tool
    // results are only in the server's state.
    onError: () => {
      client.invalidateQueries({ queryKey: keys.history(conversationId!) });
    },

    onSuccess: () => {
      // History is the source of truth and lives in the checkpointer, so
      // the turn is re-read rather than patched in from the response. One
      // extra request buys never having to keep two copies in step.
      client.invalidateQueries({ queryKey: keys.history(conversationId!) });
      // The first message becomes the chat's title.
      client.invalidateQueries({ queryKey: keys.conversations });
    },
  });
}
