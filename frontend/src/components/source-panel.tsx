"use client";

import { useEffect, useRef } from "react";
import type { Citation, RetrievedChunk } from "@/lib/types";
import { Icon } from "./icons";

export interface Source {
  label: number;
  chunk_id: string;
  filename: string;
  page: number | null;
  heading: string | null;
  text: string;
}

/** Before the final citations arrive, label n is the n-th passage that was given to the model. */
export function toSources(citations: Citation[] | null, chunks: RetrievedChunk[]): Source[] {
  return citations ?? chunks.map((chunk, i) => ({ ...chunk, label: i + 1 }));
}

export function SourcePanel({ source, onClose }: { source: Source; onClose: () => void }) {
  const heading = useRef<HTMLHeadingElement>(null);
  const close = useRef(onClose);

  useEffect(() => {
    close.current = onClose;
  });

  useEffect(() => {
    const opener = document.activeElement;
    return () => {
      if (opener instanceof HTMLElement && opener.isConnected) opener.focus();
    };
  }, []);

  useEffect(() => {
    heading.current?.focus();
  }, [source]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") close.current();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, []);

  return (
    <aside
      aria-labelledby="source-title"
      className="fixed inset-x-0 bottom-0 z-10 flex max-h-[70dvh] flex-col rounded-t-lg border-t-2 border-accent bg-surface shadow-[0_-8px_30px_rgb(0_0_0/0.25)] lg:static lg:max-h-none lg:w-96 lg:shrink-0 lg:rounded-none lg:border-t-0 lg:border-l lg:border-line lg:shadow-none"
    >
      <div className="flex items-start justify-between gap-3 px-4 pt-4">
        <h2 id="source-title" ref={heading} tabIndex={-1} className="min-w-0 text-lg leading-tight font-bold break-words">
          Source {source.label}: {source.filename}
        </h2>
        <button type="button" onClick={onClose} aria-label="Close source" className="-m-2 rounded p-2.5 hover:bg-sunken">
          <Icon name="close" />
        </button>
      </div>
      <dl className="mt-2 px-4 text-sm">
        {source.page !== null && (
          <div className="flex gap-2">
            <dt className="text-muted">Page</dt>
            <dd>{source.page}</dd>
          </div>
        )}
        {source.heading && (
          <div className="flex gap-2">
            <dt className="text-muted">Section</dt>
            <dd className="min-w-0 break-words">{source.heading}</dd>
          </div>
        )}
      </dl>
      <div className="mt-3 min-h-0 overflow-y-auto border-t px-4 py-3" tabIndex={0} role="group" aria-label="Passage">
        <p className="break-words whitespace-pre-wrap">{source.text}</p>
        <p className="mt-4 text-sm text-muted">
          This is the passage the model was given. The link proves that the source exists, not that it supports the claim.
        </p>
      </div>
    </aside>
  );
}
