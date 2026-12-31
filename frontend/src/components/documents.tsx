"use client";

import { useRef, useState, type DragEvent } from "react";
import { api, errorMessage } from "@/lib/api";
import { isPending, pollDocuments } from "@/lib/documents";
import { formatBytes, formatCount, formatDateTime } from "@/lib/format";
import { getSessionState } from "@/lib/session";
import type { DocumentInfo, DocumentStatus } from "@/lib/types";
import { useResource } from "@/lib/use-resource";
import { Icon } from "./icons";
import { Badge, Button, Dialog, EmptyState, ErrorNotice, Loading, Page, type Tone } from "./ui";

const STATUS: Record<DocumentStatus, { label: string; tone: Tone }> = {
  queued: { label: "Queued", tone: "neutral" },
  processing: { label: "Processing", tone: "accent" },
  ready: { label: "Ready", tone: "good" },
  failed: { label: "Failed", tone: "bad" },
};

export function Documents() {
  const { data, error, loading, refresh, mutate } = useResource({
    key: "documents",
    load: api.documents,
    pollMs: pollDocuments,
  });
  const [messages, setMessages] = useState<{ text: string; bad: boolean }[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<DocumentInfo | null>(null);

  async function upload(files: File[]) {
    const results: { text: string; bad: boolean }[] = [];
    const owner = getSessionState().session?.user.id;
    // One at a time: a batch would otherwise trip the API's rate limit.
    for (const file of files) {
      // The files were chosen for one account, so changing account ends the batch.
      if (getSessionState().session?.user.id !== owner) break;
      setBusy(`Uploading ${file.name}`);
      try {
        const { duplicate } = await api.uploadDocument(file);
        if (duplicate) results.push({ text: `${file.name} was already uploaded, so nothing was added.`, bad: false });
      } catch (cause) {
        results.push({ text: `${file.name}: ${errorMessage(cause)}`, bad: true });
      }
      setMessages([...results]);
      refresh();
    }
    setBusy(null);
  }

  async function loadSamples() {
    setBusy("Loading samples");
    setMessages([]);
    try {
      await api.loadSamples();
      refresh();
    } catch (cause) {
      setMessages([{ text: errorMessage(cause), bad: true }]);
    }
    setBusy(null);
  }

  return (
    <Page
      title="Documents"
      intro="Files are split into passages and indexed for both semantic and exact-word search."
      actions={
        data && data.length > 0 ? (
          <Button variant="secondary" onClick={loadSamples} disabled={busy !== null}>
            Load samples
          </Button>
        ) : null
      }
    >
      <DropZone busy={busy} onFiles={upload} />
      <div role="status" className="mt-3 space-y-1">
        {messages.map((message, i) => (
          <p key={i} className={`flex gap-2 break-words ${message.bad ? "text-bad" : "text-muted"}`}>
            {message.bad && <Icon name="alert" className="mt-0.5" />}
            <span className="min-w-0">{message.text}</span>
          </p>
        ))}
      </div>

      <div className="mt-6 space-y-4">
        {error !== null && <ErrorNotice error={error} onRetry={refresh} />}
        {loading && <Loading label="Loading documents" />}
        {data?.length === 0 && (
          <EmptyState title="No documents yet">
            <p>Upload your own, or start with a small set of made-up company documents.</p>
            <Button onClick={loadSamples} disabled={busy !== null} className="mt-3">
              Load sample documents
            </Button>
          </EmptyState>
        )}
        {data && data.length > 0 && (
          <ul className="divide-y rounded border bg-surface">
            {data.map((document) => (
              <Row key={document.id} document={document} onDelete={() => setDeleting(document)} />
            ))}
          </ul>
        )}
      </div>

      {deleting && (
        <DeleteDialog
          document={deleting}
          onClose={() => setDeleting(null)}
          onDeleted={() => {
            mutate((documents) => documents.filter((document) => document.id !== deleting.id));
            setDeleting(null);
            refresh();
          }}
        />
      )}
    </Page>
  );
}

function DropZone({ busy, onFiles }: { busy: string | null; onFiles: (files: File[]) => void }) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);

  function drop(event: DragEvent) {
    event.preventDefault();
    setOver(false);
    const files = [...event.dataTransfer.files];
    if (busy === null && files.length > 0) onFiles(files);
  }

  return (
    <div
      onDragOver={(event) => {
        event.preventDefault();
        setOver(true);
      }}
      onDragLeave={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setOver(false);
      }}
      onDrop={drop}
      className={`flex flex-wrap items-center gap-x-5 gap-y-3 rounded border-2 border-dashed px-5 py-5 ${over ? "border-accent bg-accent-wash" : "border-strong-line"}`}
    >
      <input
        ref={input}
        type="file"
        multiple
        accept=".pdf,.md,.markdown,.txt"
        aria-label="Files to upload"
        className="hidden"
        onChange={(event) => {
          const files = [...(event.target.files ?? [])];
          event.target.value = "";
          if (files.length > 0) onFiles(files);
        }}
      />
      <Button onClick={() => input.current?.click()} disabled={busy !== null}>
        <Icon name="upload" /> Choose files
      </Button>
      <p className="min-w-0 break-words" aria-live="polite">
        {busy ? (
          `${busy}…`
        ) : (
          <>
            <span className="pointer-coarse:hidden">or drop them here. </span>
            <span className="text-muted">PDF, Markdown or plain text. Scanned PDFs are not supported.</span>
          </>
        )}
      </p>
    </div>
  );
}

function Row({ document, onDelete }: { document: DocumentInfo; onDelete: () => void }) {
  const status = STATUS[document.status];
  const details = [
    formatBytes(document.byte_size),
    document.page_count ? `${document.page_count} ${document.page_count === 1 ? "page" : "pages"}` : null,
    document.chunk_count
      ? `${formatCount(document.chunk_count)} ${document.chunk_count === 1 ? "passage" : "passages"}`
      : null,
    `added ${formatDateTime(document.created_at)}`,
  ].filter(Boolean);
  return (
    <li className="flex items-center gap-3 px-4 py-3">
      <div className="min-w-0 flex-1">
        <p className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <span className="min-w-0 font-semibold break-words">{document.filename}</span>
          <span className={isPending(document) ? "pulse" : ""}>
            <Badge tone={status.tone}>{status.label}</Badge>
          </span>
        </p>
        <p className="text-sm text-muted">{details.join(", ")}</p>
        {document.error && <p className="mt-1 text-sm break-words text-bad">{document.error}</p>}
      </div>
      <Button variant="quiet" onClick={onDelete} aria-label={`Delete ${document.filename}`}>
        <Icon name="trash" />
      </Button>
    </li>
  );
}

function DeleteDialog({
  document,
  onClose,
  onDeleted,
}: {
  document: DocumentInfo;
  onClose: () => void;
  onDeleted: () => void;
}) {
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);

  async function confirm() {
    setBusy(true);
    setError(null);
    try {
      await api.deleteDocument(document.id);
      onDeleted();
    } catch (cause) {
      setError(cause);
      setBusy(false);
    }
  }

  return (
    <Dialog title="Delete this document?" onClose={onClose}>
      <p className="break-words">
        <strong>{document.filename}</strong> and its passages will be removed from search. This cannot be undone.
      </p>
      {error !== null && (
        <div className="mt-3">
          <ErrorNotice error={error} />
        </div>
      )}
      <div className="mt-4 flex gap-2">
        <Button variant="danger" onClick={confirm} disabled={busy}>
          Delete
        </Button>
        <Button variant="quiet" onClick={onClose}>
          Cancel
        </Button>
      </div>
    </Dialog>
  );
}
