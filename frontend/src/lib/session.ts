import type { AuthResponse, User } from "./types";

export interface Session {
  token: string;
  user: User;
}

export interface SessionState {
  session: Session | null;
  /** What was lost when a rejected token was replaced by a new guest session. */
  expired: "account" | "guest" | null;
}

const STORAGE_KEY = "saferoute.session";
const EMPTY: SessionState = { session: null, expired: null };

let state: SessionState = EMPTY;
let loaded = false;
const listeners = new Set<() => void>();
const switchListeners = new Set<() => void>();

function read(): Session | null {
  try {
    const value: unknown = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "null");
    if (value && typeof value === "object" && "token" in value && "user" in value) {
      return value as Session;
    }
  } catch {
    // Storage can be blocked or corrupted; the session then lives in memory only.
  }
  return null;
}

function publish(next: SessionState) {
  state = next;
  listeners.forEach((listener) => listener());
}

function load() {
  if (loaded || typeof window === "undefined") return;
  loaded = true;
  const stored = read();
  if (stored) state = { session: stored, expired: null };
  window.addEventListener("storage", (event) => {
    if (event.key !== STORAGE_KEY) return;
    const incoming = read();
    if (!incoming || incoming.token === state.session?.token) return;
    const switched = incoming.user.id !== state.session?.user.id;
    publish({ session: incoming, expired: null });
    if (switched) switchListeners.forEach((listener) => listener());
  });
}

export function getSessionState(): SessionState {
  load();
  return state;
}

export function getServerSessionState(): SessionState {
  return EMPTY;
}

export function subscribeSession(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** Runs when the person deliberately changes account, so one account's work is not shown in another. */
export function onAccountSwitch(listener: () => void): () => void {
  switchListeners.add(listener);
  return () => switchListeners.delete(listener);
}

export function saveSession(
  auth: AuthResponse,
  options: { expired?: SessionState["expired"]; switched?: boolean } = {},
) {
  const session = { token: auth.token, user: auth.user };
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(session));
  } catch {
    // See read().
  }
  loaded = true;
  publish({ session, expired: options.expired ?? null });
  if (options.switched) switchListeners.forEach((listener) => listener());
}

export function dismissExpired() {
  publish({ ...state, expired: null });
}
