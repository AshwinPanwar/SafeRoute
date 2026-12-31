import { beforeEach, describe, expect, it, vi } from "vitest";

const reply = (status: number, body: unknown) => new Response(JSON.stringify(body), { status });
const guest = (n: number) => reply(200, { token: `t${n}`, user: { id: `u${n}`, email: null, is_guest: true } });

/** Fresh modules for each test, because the session is module state. */
async function setup(handler: (path: string, token: string | null, init: RequestInit) => Response) {
  vi.resetModules();
  const calls: string[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init: RequestInit) => {
      const path = new URL(url).pathname;
      calls.push(path);
      return handler(path, new Headers(init.headers).get("Authorization"), init);
    }),
  );
  return { calls, ...(await import("./api")), session: await import("./session") };
}

beforeEach(() => localStorage.clear());

describe("session handling", () => {
  it("creates one guest for concurrent requests", async () => {
    const { api, calls } = await setup((path) => (path.endsWith("guest") ? guest(1) : reply(200, { runs: [] })));
    await Promise.all([api.runs(), api.runs(), api.runs()]);
    expect(calls.filter((path) => path.endsWith("guest"))).toHaveLength(1);
  });

  it("replaces a rejected token once and repeats the request", async () => {
    let created = 0;
    const { api, calls } = await setup((path, token) => {
      if (path.endsWith("guest")) return guest(++created);
      return token === "Bearer t2" ? reply(200, { runs: [] }) : reply(401, { error: { message: "Bad token" } });
    });
    await expect(Promise.all([api.runs(), api.runs()])).resolves.toEqual([[], []]);
    expect(created).toBe(2);
    expect(calls.filter((path) => path === "/api/runs")).toHaveLength(4);
  });

  it("does not loop when every token is rejected", async () => {
    let created = 0;
    const { api, calls } = await setup((path) =>
      path.endsWith("guest") ? guest(++created) : reply(401, { error: { type: "unauthorized", message: "No" } }),
    );
    await expect(api.runs()).rejects.toMatchObject({ status: 401, message: "No" });
    expect(calls).toEqual(["/api/auth/guest", "/api/runs", "/api/auth/guest", "/api/runs"]);
  });

  it("says so when a signed-in user's token expires", async () => {
    localStorage.setItem(
      "saferoute.session",
      JSON.stringify({ token: "old", user: { id: "u", email: "a@example.com", is_guest: false } }),
    );
    const { api, session } = await setup((path, token) => {
      if (path.endsWith("guest")) return guest(1);
      return token === "Bearer old" ? reply(401, {}) : reply(200, { runs: [] });
    });
    await api.runs();
    expect(session.getSessionState()).toMatchObject({ expired: "account", session: { user: { is_guest: true } } });
  });

  const signIn = (token: string, id: string, email: string | null) =>
    localStorage.setItem("saferoute.session", JSON.stringify({ token, user: { id, email, is_guest: email === null } }));

  it("says so when a guest session is replaced", async () => {
    signIn("old", "g", null);
    const { api, session } = await setup((path, token) => {
      if (path.endsWith("guest")) return guest(1);
      return token === "Bearer old" ? reply(401, {}) : reply(200, { runs: [] });
    });
    await api.runs();
    expect(session.getSessionState().expired).toBe("guest");
  });

  it("does not repeat a signed-in user's write as a guest", async () => {
    signIn("old", "u", "a@example.com");
    const { api, calls, session } = await setup((path) => (path.endsWith("guest") ? guest(1) : reply(401, {})));
    await expect(api.uploadDocument(new File(["x"], "private.md"))).rejects.toMatchObject({ type: "session_ended" });
    expect(calls).toEqual(["/api/documents", "/api/auth/guest"]);
    expect(session.getSessionState().expired).toBe("account");
  });

  it("keeps a login that finishes while a guest is being created", async () => {
    signIn("old", "g", null);
    const { api, authenticate, session } = await setup((path, token) => {
      if (path.endsWith("login")) return reply(200, { token: "b", user: { id: "b", email: "b@x.co", is_guest: false } });
      return token === "Bearer old" ? reply(401, {}) : reply(200, { runs: [] });
    });
    const direct = fetch;
    let release!: () => void;
    const held = new Promise<void>((resolve) => (release = resolve));
    vi.stubGlobal("fetch", async (url: string, init: RequestInit) => {
      if (!url.endsWith("guest")) return direct(url, init);
      await held;
      return guest(2);
    });
    const write = api.startRun("send it");
    const read = api.runs();
    await authenticate("login", "b@x.co", "password");
    release();
    await expect(read).resolves.toEqual([]);
    await expect(write).rejects.toMatchObject({ type: "session_ended" });
    expect(session.getSessionState().session?.token).toBe("b");
  });

  it("explains a registration whose guest session has ended, and lets the next one succeed", async () => {
    signIn("old", "g", null);
    const { authenticate, session } = await setup((path, token) => {
      if (path.endsWith("guest")) return guest(1);
      if (token === "Bearer old") return reply(401, {});
      return reply(200, { token: "x", user: { id: "u1", email: "a@example.com", is_guest: false } });
    });
    await expect(authenticate("register", "a@example.com", "password")).rejects.toThrow(/cannot be kept/);
    await authenticate("register", "a@example.com", "password");
    expect(session.getSessionState().session?.token).toBe("x");
  });

  it("sends the guest token when registering, but not when logging in", async () => {
    const tokens: Record<string, string | null> = {};
    const { authenticate, ensureSession } = await setup((path, token) => {
      if (path.endsWith("guest")) return guest(1);
      tokens[path] = token;
      return reply(200, { token: "x", user: { id: "u1", email: "a@example.com", is_guest: false } });
    });
    await ensureSession();
    await authenticate("login", "a@example.com", "password");
    expect(tokens["/api/auth/login"]).toBeNull();
    localStorage.clear();
    const second = await setup((path, token) => {
      if (path.endsWith("guest")) return guest(1);
      tokens[path] = token;
      return reply(200, { token: "x", user: { id: "u1", email: "a@example.com", is_guest: false } });
    });
    await second.ensureSession();
    await second.authenticate("register", "a@example.com", "password");
    expect(tokens["/api/auth/register"]).toBe("Bearer t1");
  });
});

describe("errors", () => {
  it("reports an unreachable backend as status 0", async () => {
    const { api } = await setup(() => {
      throw new TypeError("Failed to fetch");
    });
    await expect(api.runs()).rejects.toMatchObject({ status: 0, unreachable: true });
  });

  it("survives an error page that is not JSON", async () => {
    const { api } = await setup((path) => (path.endsWith("guest") ? guest(1) : new Response("<html>", { status: 502 })));
    await expect(api.runs()).rejects.toMatchObject({ status: 502, message: "The API answered with HTTP 502." });
  });

  it("tells a duplicate upload from a new one", async () => {
    const { api } = await setup((path) => (path.endsWith("guest") ? guest(1) : reply(200, { id: "d" })));
    await expect(api.uploadDocument(new File(["x"], "x.md"))).resolves.toMatchObject({ duplicate: true });
  });
});
