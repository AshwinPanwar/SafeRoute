"use client";

import { useLayoutEffect, useRef, type ButtonHTMLAttributes, type ReactNode } from "react";
import { API_URL, ApiError, errorMessage } from "@/lib/api";
import { Icon } from "./icons";

const VARIANTS = {
  primary: "bg-accent text-on-accent border-transparent hover:opacity-90",
  secondary: "bg-surface text-ink border-strong-line hover:bg-sunken",
  danger: "bg-surface text-bad border-bad hover:bg-bad-wash",
  quiet: "bg-transparent text-ink border-transparent hover:bg-sunken",
};

export function Button({
  variant = "primary",
  className = "",
  type = "button",
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: keyof typeof VARIANTS }) {
  return (
    <button
      type={type}
      className={`inline-flex min-h-9 items-center justify-center gap-2 rounded border px-3 py-1 font-semibold whitespace-nowrap disabled:cursor-not-allowed disabled:opacity-50 pointer-coarse:min-h-11 ${VARIANTS[variant]} ${className}`}
      {...props}
    />
  );
}

export function Page({
  title,
  intro,
  actions,
  children,
}: {
  title: string;
  intro?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="mx-auto w-full max-w-6xl px-4 py-6 md:px-8">
      <header className="mb-6 flex flex-wrap items-end justify-between gap-x-6 gap-y-3">
        <div className="min-w-0 max-w-2xl">
          <h1 className="text-2xl leading-tight font-bold">{title}</h1>
          {intro && <p className="mt-1 text-muted">{intro}</p>}
        </div>
        {actions && <div className="flex flex-wrap gap-2">{actions}</div>}
      </header>
      {children}
    </div>
  );
}

const TONES = {
  neutral: "text-muted border-line",
  good: "text-good border-current",
  warn: "text-warn border-current",
  bad: "text-bad border-current",
  accent: "text-accent border-current",
};
export type Tone = keyof typeof TONES;

export function Badge({ tone = "neutral", title, children }: { tone?: Tone; title?: string; children: ReactNode }) {
  return (
    <span
      title={title}
      className={`inline-flex items-center rounded border px-1.5 text-[13px] leading-5 font-semibold whitespace-nowrap ${TONES[tone]}`}
    >
      {children}
    </span>
  );
}

export function SimulatedBadge() {
  return (
    <Badge tone="warn" title="This text came from a built-in mock provider, not from an AI model.">
      Simulated
    </Badge>
  );
}

export function Notice({
  tone,
  children,
  action,
}: {
  tone: "warn" | "bad";
  children: ReactNode;
  action?: ReactNode;
}) {
  return (
    <div
      role={tone === "bad" ? "alert" : "status"}
      className={`flex flex-wrap items-center gap-x-3 gap-y-2 rounded px-3 py-2 ${tone === "bad" ? "bg-bad-wash" : "bg-warn-wash"}`}
    >
      <Icon name="alert" className={tone === "bad" ? "text-bad" : "text-warn"} />
      <div className="min-w-0 flex-1 basis-52 break-words">{children}</div>
      {action}
    </div>
  );
}

/** Explains a failure by what the reader can do about it. */
export function ErrorNotice({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  // A reference helps with a server fault. For a 4xx, the message already says what to change.
  const requestId = error instanceof ApiError && error.status >= 500 ? error.requestId : null;
  return (
    <Notice
      tone="bad"
      action={
        onRetry && (
          <Button variant="secondary" onClick={onRetry}>
            Try again
          </Button>
        )
      }
    >
      {error instanceof ApiError && error.unreachable ? (
        <>
          <strong>The backend is unreachable.</strong> Nothing answered at{" "}
          <span className="font-mono break-all">{API_URL}</span>. It may be starting up, or offline.
        </>
      ) : (
        <>
          {errorMessage(error)}
          {requestId && <span className="block font-mono text-[13px] break-all text-muted">Request {requestId}</span>}
        </>
      )}
    </Notice>
  );
}

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="rounded border border-dashed border-strong-line px-5 py-8">
      <h2 className="text-lg font-bold">{title}</h2>
      {children && <div className="mt-1 max-w-xl text-muted">{children}</div>}
    </div>
  );
}

export function Loading({ label, rows = 3 }: { label: string; rows?: number }) {
  return (
    <div role="status">
      <span className="sr-only">{label}</span>
      {Array.from({ length: rows }, (_, i) => (
        <div key={i} className="pulse mb-2 h-12 rounded bg-sunken" />
      ))}
    </div>
  );
}

export function Dialog({
  title,
  onClose,
  children,
}: {
  title: string;
  onClose: () => void;
  children: ReactNode;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  // A layout effect, because focus can only be handed back before React removes the dialog.
  useLayoutEffect(() => {
    const dialog = ref.current;
    const opener = document.activeElement;
    if (dialog && !dialog.open) dialog.showModal();
    return () => {
      dialog?.close();
      if (opener instanceof HTMLElement && opener.isConnected) opener.focus();
    };
  }, []);
  return (
    <dialog
      ref={ref}
      aria-labelledby="dialog-title"
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
      className="m-auto w-[min(26rem,calc(100vw-2rem))] rounded-md border bg-surface p-0 text-ink"
    >
      <div className="p-5">
        <div className="mb-3 flex items-start justify-between gap-3">
          <h2 id="dialog-title" className="text-lg leading-tight font-bold">
            {title}
          </h2>
          <button type="button" onClick={onClose} aria-label="Close" className="-m-2 rounded p-2 hover:bg-sunken">
            <Icon name="close" />
          </button>
        </div>
        {children}
      </div>
    </dialog>
  );
}
