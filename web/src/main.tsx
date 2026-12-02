import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { Toaster } from "sonner";

import App from "./App";
import "./index.css";

const client = new QueryClient({
  defaultOptions: {
    queries: {
      // A chat turn is a POST that costs money; a failed read is cheap to
      // retry once. Retrying mutations is never right here, which is
      // React Query's default and is left alone.
      retry: 1,
      refetchOnWindowFocus: false,
      staleTime: 5_000,
    },
  },
});

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={client}>
      <App />
      {/* Toasts live at the root, outside every panel's stacking context.
          The first attempt put the upload warning inside the documents
          panel, where it shared a position and a z-index with the document
          dropdown -- so the message rendered correctly and was painted
          over by the list every time. */}
      <Toaster
        theme="dark"
        position="bottom-right"
        richColors
        closeButton
        toastOptions={{
          style: {
            background: "var(--color-ink-850)",
            border: "1px solid var(--color-ink-700)",
            color: "var(--color-ink-100)",
          },
        }}
      />
    </QueryClientProvider>
  </StrictMode>,
);
