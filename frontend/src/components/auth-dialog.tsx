"use client";

import { useState, type FormEvent } from "react";
import { authenticate } from "@/lib/api";
import { Button, Dialog, ErrorNotice } from "./ui";

export type AuthMode = "register" | "login";

export function AuthDialog({ initialMode, onClose }: { initialMode: AuthMode; onClose: () => void }) {
  const [mode, setMode] = useState(initialMode);
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const registering = mode === "register";

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    setBusy(true);
    setError(null);
    try {
      await authenticate(mode, String(form.get("email")), String(form.get("password")));
      onClose();
    } catch (cause) {
      setError(cause);
      setBusy(false);
    }
  }

  return (
    <Dialog title={registering ? "Keep your work" : "Sign in"} onClose={onClose}>
      <p className="mb-4 text-muted">
        {registering
          ? "Create an account to come back to this session's documents and runs later."
          : "This switches to your account. Work from the current guest session stays behind, so create an account instead if you want to keep it."}
      </p>
      <form onSubmit={submit} className="space-y-3">
        <label className="block font-semibold">
          Email
          <input name="email" type="email" autoComplete="email" required className="field mt-1 font-normal" />
        </label>
        <label className="block font-semibold">
          Password
          <input
            name="password"
            type="password"
            autoComplete={registering ? "new-password" : "current-password"}
            required
            minLength={registering ? 8 : undefined}
            aria-describedby={registering ? "password-hint" : undefined}
            className="field mt-1 font-normal"
          />
          {registering && (
            <span id="password-hint" className="text-sm font-normal text-muted">
              At least 8 characters.
            </span>
          )}
        </label>
        {error !== null && <ErrorNotice error={error} />}
        <div className="flex flex-wrap items-center gap-2 pt-1">
          <Button type="submit" disabled={busy}>
            {registering ? "Create account" : "Sign in"}
          </Button>
          <Button
            variant="quiet"
            onClick={() => {
              setMode(registering ? "login" : "register");
              setError(null);
            }}
          >
            {registering ? "I have an account" : "Create an account"}
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
