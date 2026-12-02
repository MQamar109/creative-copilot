import { useEffect, useState } from "react";

import ChatPanel from "./components/ChatPanel";
import Sidebar from "./components/Sidebar";
import { useConversations, useCreateConversation } from "./hooks";

export default function App() {
  const conversations = useConversations();
  const create = useCreateConversation();
  const [active, setActive] = useState<string | null>(null);
  const [menuOpen, setMenuOpen] = useState(false);

  // Open the most recent chat on load, so a returning visitor lands where
  // they left off rather than on an empty screen they have to click out of.
  useEffect(() => {
    if (!active && conversations.data?.length) {
      setActive(conversations.data[0].id);
    }
  }, [active, conversations.data]);

  const startChat = async () => {
    const chat = await create.mutateAsync(undefined);
    setActive(chat.id);
    setMenuOpen(false);
  };

  return (
    <div className="flex h-full overflow-hidden bg-ink-950">
      {/* Narrow screens get the sidebar as an overlay rather than a second
          column: at 400px wide, two columns means neither is usable. */}
      <div
        className={`${
          menuOpen ? "translate-x-0" : "-translate-x-full"
        } fixed inset-y-0 left-0 z-30 w-72 transition-transform duration-200 md:static md:translate-x-0`}
      >
        <Sidebar
          conversations={conversations}
          active={active}
          onSelect={(id) => {
            setActive(id);
            setMenuOpen(false);
          }}
          onNew={startChat}
          creating={create.isPending}
        />
      </div>

      {menuOpen && (
        <button
          type="button"
          aria-label="Close the chat list"
          onClick={() => setMenuOpen(false)}
          className="fixed inset-0 z-20 bg-ink-950/70 md:hidden"
        />
      )}

      <main className="flex min-w-0 flex-1 flex-col">
        <ChatPanel
          conversationId={active}
          onNew={startChat}
          onOpenMenu={() => setMenuOpen(true)}
        />
      </main>
    </div>
  );
}
