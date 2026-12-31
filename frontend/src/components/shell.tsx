"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useCallback, useEffect, useState, useSyncExternalStore, type ReactNode } from "react";
import { ensureSession, signOut } from "@/lib/api";
import { dismissExpired, getServerSessionState, getSessionState, subscribeSession } from "@/lib/session";
import { AuthDialog, type AuthMode } from "./auth-dialog";
import { Icon, type IconName } from "./icons";
import { Button, ErrorNotice, Loading, Notice } from "./ui";

const NAV: { href: string; label: string; icon: IconName }[] = [
  { href: "/", label: "Chat", icon: "chat" },
  { href: "/documents", label: "Documents", icon: "documents" },
  { href: "/retrieval", label: "Retrieval", icon: "retrieval" },
  { href: "/runs", label: "Runs", icon: "runs" },
  { href: "/health", label: "Health", icon: "health" },
];

export function Shell({ children }: { children: ReactNode }) {
  const { session, expired } = useSyncExternalStore(subscribeSession, getSessionState, getServerSessionState);
  const [error, setError] = useState<unknown>(null);
  const [auth, setAuth] = useState<AuthMode | null>(null);

  const connect = useCallback(async () => {
    try {
      await ensureSession();
      setError(null);
    } catch (cause) {
      setError(cause);
    }
  }, []);

  useEffect(() => {
    // State changes only after the request settles.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void connect();
  }, [connect]);

  async function handleSignOut() {
    try {
      await signOut();
      setError(null);
    } catch (cause) {
      setError(cause);
    }
  }

  const user = session?.user;
  return (
    <div className="grid h-dvh grid-rows-[auto_minmax(0,1fr)_auto] md:grid-cols-[13rem_minmax(0,1fr)] md:grid-rows-1">
      <a
        href="#main"
        className="sr-only z-20 bg-accent px-3 py-2 text-on-accent focus:not-sr-only focus:absolute focus:top-2 focus:left-2"
      >
        Skip to content
      </a>

      <header className="flex items-center justify-between gap-3 border-b bg-surface px-4 py-2 md:flex-col md:items-stretch md:justify-start md:border-r md:border-b-0 md:px-3 md:py-5">
        <Link href="/" className="flex items-center gap-2 rounded text-xl font-extrabold md:px-2">
          <Mark />
          SafeRoute
        </Link>
        <Nav className="mt-6 hidden flex-col gap-0.5 md:flex" />
        {user && (
          <div className="flex min-w-0 items-center gap-1 md:mt-auto md:block md:border-t md:px-2 md:pt-4">
            <p className="hidden min-w-0 md:block">
              <span className="block truncate font-semibold" title={user.email ?? undefined}>
                {user.email ?? "Guest session"}
              </span>
              {user.is_guest && (
                <span className="mb-2 block text-sm text-muted">Only this browser can open your work.</span>
              )}
            </p>
            {user.is_guest ? (
              <>
                <Button variant="secondary" onClick={() => setAuth("register")} className="md:w-full">
                  Keep my work
                </Button>
                <Button variant="quiet" onClick={() => setAuth("login")} className="max-md:px-2 md:mt-1 md:w-full">
                  Sign in
                </Button>
              </>
            ) : (
              <Button variant="quiet" onClick={handleSignOut} title={user.email ?? undefined} className="md:mt-2 md:w-full">
                Sign out
              </Button>
            )}
          </div>
        )}
      </header>

      <main id="main" tabIndex={-1} className="min-w-0 overflow-y-auto outline-none">
        {expired !== null && (
          <div className="px-4 pt-4 md:px-8">
            <Notice
              tone="warn"
              action={
                <>
                  {expired === "account" && (
                    <Button variant="secondary" onClick={() => setAuth("login")}>
                      Sign in
                    </Button>
                  )}
                  <Button variant="quiet" onClick={dismissExpired}>
                    Dismiss
                  </Button>
                </>
              }
            >
              {expired === "account"
                ? "Your sign-in expired, so this is now a guest session. Sign in again to see your work."
                : "Your guest session ended, so a new one has started. Its documents and runs can no longer be opened."}
            </Notice>
          </div>
        )}
        {error !== null && (
          <div className="px-4 pt-6 md:px-8">
            <ErrorNotice error={error} onRetry={connect} />
          </div>
        )}
        {session ? (
          // A different user means different data, so every page starts again.
          <div key={session.user.id} className="h-full">
            {children}
          </div>
        ) : (
          error === null && (
            <div className="mx-auto max-w-6xl px-4 py-6 md:px-8">
              <Loading label="Starting a session" />
            </div>
          )
        )}
      </main>

      <Nav className="grid grid-cols-5 border-t bg-surface pb-[env(safe-area-inset-bottom)] md:hidden" compact />
      {auth && <AuthDialog initialMode={auth} onClose={() => setAuth(null)} />}
    </div>
  );
}

function Nav({ className, compact = false }: { className: string; compact?: boolean }) {
  const pathname = usePathname();
  return (
    <nav aria-label="Main" className={className}>
      {NAV.map(({ href, label, icon }) => {
        const active = href === "/" ? pathname === "/" : pathname.startsWith(href);
        return (
          <Link
            key={href}
            href={href}
            aria-current={active ? "page" : undefined}
            className={`flex items-center font-semibold ${
              compact
                ? "min-h-13 flex-col justify-center gap-0.5 text-xs -outline-offset-2"
                : "min-h-9 gap-2.5 rounded px-2"
            } ${active ? "text-accent" : "text-ink"} ${compact ? "" : active ? "bg-accent-wash" : "hover:bg-sunken"}`}
          >
            <Icon name={icon} />
            {label}
          </Link>
        );
      })}
    </nav>
  );
}

/** The product in one drawing: a line that bends around a blocked point. */
function Mark() {
  return (
    <svg viewBox="0 0 20 28" width="18" height="25" aria-hidden="true">
      <path
        d="M10 26v-6l-6-5v-3l6-5V2"
        fill="none"
        stroke="var(--accent)"
        strokeWidth="4"
        strokeLinejoin="round"
        strokeLinecap="round"
      />
      <circle cx="14.5" cy="13.5" r="3" fill="var(--bad)" />
    </svg>
  );
}
