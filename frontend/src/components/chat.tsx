"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore, type FormEvent } from "react";
import { api } from "@/lib/api";
import { chatStore, type Turn } from "@/lib/chat-store";
import { pollDocuments } from "@/lib/documents";
import { describeTrace, isMockProvider } from "@/lib/trace";
import { useResource } from "@/lib/use-resource";
import { Icon } from "./icons";
import { Markdown } from "./markdown";
import { StatusCard } from "./route-trace";
import { SourcePanel, toSources, type Source } from "./source-panel";
import { Button, Notice } from "./ui";

const EMPTY: Turn[] = [];
const EXAMPLES = [
  "What does ERR-4012 mean, and how is it fixed?",
  "How long does a customer have to return an item?",
  "A customer was charged twice. What should we do?",
];

export function Chat() {
  const turns = useSyncExternalStore(chatStore.subscribe, chatStore.getSnapshot, () => EMPTY);
  const [draft, setDraft] = useState("");
  const [useDocuments, setUseDocuments] = useState(true);
  const [startWith, setStartWith] = useState("");
  const [open, setOpen] = useState<Source | null>(null);
  const health = useResource({ key: "providers", load: api.health });
  const documents = useResource({ key: "documents", load: api.documents, pollMs: pollDocuments });
  const input = useRef<HTMLTextAreaElement>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const pinned = useRef(true);
  const last = turns.at(-1);
  const streaming = last?.status === "streaming";

  useEffect(() => {
    const element = scroller.current;
    if (element && pinned.current) element.scrollTop = element.scrollHeight;
  }, [turns]);

  function send(prompt: string) {
    const text = prompt.trim();
    if (!text || streaming) return;
    pinned.current = true;
    chatStore.send(text, { useDocuments, startWith: startWith || null });
    setDraft("");
    input.current?.focus();
  }

  const noDocuments = documents.data?.every((document) => document.status !== "ready") ?? false;

  return (
    <div className="flex h-full min-h-0">
      <div className="flex min-w-0 flex-1 flex-col">
        <div
          ref={scroller}
          onScroll={(event) => {
            const { scrollHeight, scrollTop, clientHeight } = event.currentTarget;
            pinned.current = scrollHeight - scrollTop - clientHeight < 80;
          }}
          className="min-h-0 flex-1 overflow-y-auto"
        >
          <div className="mx-auto max-w-3xl px-4 py-6">
            <div className="flex items-center justify-between gap-3">
              <h1 className="text-2xl leading-tight font-bold">Chat</h1>
              {turns.length > 0 && (
                <Button
                  variant="quiet"
                  onClick={() => {
                    chatStore.clear();
                    setOpen(null);
                  }}
                >
                  New conversation
                </Button>
              )}
            </div>
            {turns.length === 0 ? (
              <div className="mt-2">
                <p className="max-w-xl text-muted">
                  Every answer shows the route it took. If a provider fails or goes silent, SafeRoute moves to the next
                  one and tells you why.
                </p>
                <h2 className="mt-8 font-bold">Try asking</h2>
                <p className="mb-2 text-sm text-muted">These suit the sample documents.</p>
                <ul className="border-t">
                  {EXAMPLES.map((example) => (
                    <li key={example} className="border-b">
                      <button
                        type="button"
                        onClick={() => send(example)}
                        className="flex min-h-11 w-full items-center justify-between gap-3 py-2 text-left hover:text-accent"
                      >
                        {example}
                        <Icon name="chevron" size={16} />
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            ) : (
              <ol className="mt-4 space-y-8">
                {turns.map((turn) => (
                  <TurnView key={turn.id} turn={turn} onOpen={setOpen} />
                ))}
              </ol>
            )}
          </div>
        </div>

        <p role="status" className="sr-only">
          {last && announce(last)}
        </p>

        <form
          onSubmit={(event: FormEvent) => {
            event.preventDefault();
            send(draft);
          }}
          className="border-t bg-surface"
        >
          <div className="mx-auto max-w-3xl px-4 py-3">
            {useDocuments && noDocuments && (
              <p className="mb-2 text-sm text-warn">
                No documents are ready, so there is nothing to search.{" "}
                <Link href="/documents" className="font-semibold underline">
                  Add documents
                </Link>
              </p>
            )}
            <div className="flex items-end gap-2">
              <label className="sr-only" htmlFor="prompt">
                Message
              </label>
              <textarea
                id="prompt"
                ref={input}
                value={draft}
                rows={1}
                placeholder="Ask a question"
                onChange={(event) => setDraft(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                    event.preventDefault();
                    send(draft);
                  }
                }}
                className="field field-sizing-content max-h-40 min-h-11 resize-none py-2.5"
              />
              {streaming ? (
                <Button variant="danger" onClick={chatStore.stop} className="min-h-11">
                  <Icon name="stop" /> Stop
                </Button>
              ) : (
                <Button type="submit" disabled={!draft.trim()} className="min-h-11">
                  <Icon name="send" /> Send
                </Button>
              )}
            </div>
            <div className="mt-2 flex flex-wrap items-center gap-x-5 gap-y-1 text-sm">
              <label className="flex min-h-8 items-center gap-2 pointer-coarse:min-h-11">
                <input
                  type="checkbox"
                  checked={useDocuments}
                  onChange={(event) => setUseDocuments(event.target.checked)}
                  className="size-4 accent-accent"
                />
                Use my documents
              </label>
              <label className="flex min-h-8 items-center gap-2 pointer-coarse:min-h-11">
                Start with
                <select
                  value={startWith}
                  onChange={(event) => setStartWith(event.target.value)}
                  className="rounded border border-strong-line bg-surface px-1.5 py-0.5 pointer-coarse:min-h-9 pointer-coarse:text-base"
                >
                  <option value="">default order</option>
                  {health.data?.providers.map((provider) => (
                    <option key={provider.name}>{provider.name}</option>
                  ))}
                </select>
              </label>
            </div>
          </div>
        </form>
      </div>
      {open && <SourcePanel source={open} onClose={() => setOpen(null)} />}
    </div>
  );
}

function announce(turn: Turn): string {
  if (turn.status === "failed") return `The request failed. ${turn.error ?? ""}`;
  if (turn.status === "stopped") return "Stopped.";
  if (turn.status === "done" && turn.cutOff) return `${describeTrace(turn.trace)}. The answer is incomplete.`;
  const reset = turn.trace.resets > 0 && !turn.trace.done ? "Partial answer cleared. " : "";
  return reset + describeTrace(turn.trace);
}

function TurnView({ turn, onOpen }: { turn: Turn; onOpen: (source: Source) => void }) {
  const { citations, sources, trace } = turn;
  const available = useMemo(
    () => toSources(citations?.citations ?? null, sources?.chunks ?? []),
    [citations, sources],
  );
  const labels = useMemo(() => new Set(available.map((source) => source.label)), [available]);
  const cite = useCallback(
    (label: number) => {
      const source = available.find((candidate) => candidate.label === label);
      if (source) onOpen(source);
    },
    [available, onOpen],
  );
  const active = turn.status === "streaming";
  const provider = trace.done?.provider ?? trace.hops.at(-1)?.provider;

  return (
    <li>
      <h2 className="mb-3 text-lg leading-snug font-bold break-words whitespace-pre-wrap">
        <span className="sr-only">You asked: </span>
        {turn.prompt}
      </h2>
      <StatusCard trace={trace} active={active} />
      <div className="mt-3 space-y-3">
        {sources?.degraded && (
          <Notice tone="warn">
            Semantic search was unavailable, so only keyword matches were used.
            {sources.degraded_reason && ` ${sources.degraded_reason}`}
          </Notice>
        )}
        {active && trace.resets > 0 && turn.text === "" && (
          <Notice tone="warn">The partial answer was cleared. Starting again with the next provider.</Notice>
        )}
        {turn.text !== "" && (
          <div aria-busy={active}>
            {isMockProvider(provider) && (
              <p className="mb-1 text-sm font-semibold text-warn">Simulated answer, not written by an AI model</p>
            )}
            <Markdown text={turn.text} labels={labels} onCite={cite} />
          </div>
        )}
        {turn.cutOff !== null && (
          <Notice tone="warn">
            {turn.cutOff === "length"
              ? "The answer is incomplete: the model reached its length limit."
              : "The answer is incomplete: the provider's content filter stopped it."}
          </Notice>
        )}
        {turn.status === "stopped" && (
          <p className="text-sm text-muted">{turn.text ? "Stopped before the answer was complete." : "Stopped before any text arrived."}</p>
        )}
        {turn.status === "failed" && <Notice tone="bad">{turn.error}</Notice>}
        {turn.status === "done" && turn.text === "" && turn.cutOff === null && <p className="text-muted">The provider sent an empty answer.</p>}
        {citations && citations.removed_labels.length > 0 && (
          <p className="text-sm text-muted">
            Removed {citations.removed_labels.length === 1 ? "a citation" : `${citations.removed_labels.length} citations`}{" "}
            that did not match any source.
          </p>
        )}
        {citations && citations.citations.length > 0 && (
          <div className="border-t pt-2">
            <h3 className="text-sm font-bold">Sources</h3>
            <ul>
              {citations.citations.map((citation) => (
                <li key={citation.label}>
                  <button
                    type="button"
                    onClick={() => onOpen(citation)}
                    className="flex min-h-8 w-full items-baseline gap-2 py-1 text-left text-sm hover:text-accent pointer-coarse:min-h-11"
                  >
                    <span className="font-bold tabular-nums">{citation.label}</span>
                    <span className="min-w-0 break-words">
                      {citation.filename}
                      <span className="text-muted">
                        {citation.page !== null && `, page ${citation.page}`}
                        {citation.heading && `, ${citation.heading}`}
                      </span>
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          </div>
        )}
        {turn.useDocuments && sources?.chunks.length === 0 && !active && (
          <p className="text-sm text-muted">No passages matched, so this answer has no sources.</p>
        )}
      </div>
    </li>
  );
}
