import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApprovalCard } from "./approval-card";
import { Chat } from "./chat";
import { Documents } from "./documents";
import { Markdown } from "./markdown";
import { summarise } from "./run-detail";
import { saveSession } from "@/lib/session";
import type { Approval, RunStep } from "@/lib/types";

afterEach(cleanup);

describe("Markdown", () => {
  const show = (text: string, labels = [1]) => {
    const onCite = vi.fn();
    const { container } = render(<Markdown text={text} labels={new Set(labels)} onCite={onCite} />);
    return { container, onCite };
  };

  it("does not create elements from HTML, load images or keep script links", () => {
    const { container } = show(
      '<script>x</script><img src="https://evil.example/a"><b onclick="x">hi</b>\n\n![secret](https://evil.example/?q=data)\n\n[go](javascript:alert(1))',
    );
    expect(container.querySelector("script, img, b")).toBeNull();
    expect(container.querySelector("a")?.getAttribute("href") ?? "").not.toContain("javascript");
  });

  it("opens the cited source, and leaves unknown labels and code alone", async () => {
    const { container, onCite } = show("Refunds take **14 days [1]** [7]. Use `items[1]`.");
    expect(screen.getAllByRole("button")).toHaveLength(1);
    await userEvent.click(screen.getByRole("button", { name: "Show source 1" }));
    expect(onCite).toHaveBeenCalledWith(1);
    expect(container.textContent).toContain("[7]");
    expect(container.querySelector("code")?.textContent).toBe("items[1]");
  });

  it("leaves indexes in prose alone, like the backend", () => {
    const { container } = show("Swap a[1] and my_list[1], [text][1] and [[1]], within 14 days[1][2].", [1, 2]);
    expect(screen.getAllByRole("button").map((button) => button.textContent)).toEqual(["1", "2"]);
    expect(container.textContent).toContain("Swap a[1] and my_list[1], [text][1] and [[1]], within 14 days12.");
  });
});

describe("ApprovalCard", () => {
  const approval: Approval = {
    id: "a1",
    tool: "send_email",
    arguments: { to: "sam@example.com", subject: "**Not bold**", body: `Line one\n${"long ".repeat(200)}end` },
    expires_at: new Date(Date.now() + 3_600_000).toISOString(),
    status: "pending",
  };
  let requests: { path: string; body: unknown }[];

  const setup = (status: number) => {
    requests = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init: RequestInit) => {
        requests.push({ path: new URL(url).pathname, body: JSON.parse(String(init.body)) });
        return new Response(JSON.stringify(status === 200 ? {} : { error: { message: "Refused" } }), { status });
      }),
    );
    const onSettled = vi.fn(async () => undefined);
    render(<ApprovalCard approval={approval} onSettled={onSettled} />);
    return onSettled;
  };

  beforeEach(() => {
    localStorage.setItem(
      "saferoute.session",
      JSON.stringify({ token: "t", user: { id: "u", email: null, is_guest: true } }),
    );
  });

  it("shows every argument whole and unformatted", () => {
    setup(200);
    const shown = [...document.querySelectorAll("pre")].map((element) => element.textContent);
    expect(shown).toEqual(Object.values(approval.arguments as Record<string, string>));
  });

  it("counts down to the expiry", () => {
    vi.useFakeTimers({ now: Date.parse(approval.expires_at) - 120_000 });
    try {
      setup(200);
      expect(document.body.textContent).toContain("expires in 2 min");
      act(() => void vi.advanceTimersByTime(60_000));
      expect(document.body.textContent).toContain("expires in 1 min");
      act(() => void vi.advanceTimersByTime(61_000));
      expect(document.body.textContent).toContain("has expired");
    } finally {
      vi.useRealTimers();
    }
  });

  it("sends one decision with its reason, even on a double click", async () => {
    const onSettled = setup(200);
    await userEvent.type(screen.getByRole("textbox"), "Wrong recipient");
    await userEvent.dblClick(screen.getByRole("button", { name: "Reject" }));
    await waitFor(() => expect(onSettled).toHaveBeenCalledWith(null));
    expect(requests).toEqual([{ path: "/api/approvals/a1", body: { decision: "reject", reason: "Wrong recipient" } }]);
  });

  it.each([
    [409, /already decided/],
    [410, /expired/],
  ])("hands over to the run after HTTP %i", async (status, message) => {
    const onSettled = setup(status);
    await userEvent.click(screen.getByRole("button", { name: "Approve" }));
    await waitFor(() => expect(onSettled).toHaveBeenCalledWith(expect.stringMatching(message)));
  });

  it("stays open after an error that can be retried", async () => {
    const onSettled = setup(500);
    await userEvent.click(screen.getByRole("button", { name: "Approve" }));
    expect((await screen.findByRole("alert")).textContent).toContain("Refused");
    expect(onSettled).not.toHaveBeenCalled();
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Approve" }).disabled).toBe(false);
  });
});

describe("documents", () => {
  const auth = (id: string) => ({ token: id, user: { id, email: null, is_guest: true } });
  beforeEach(() => saveSession(auth("a")));

  it("ends a batch of uploads when the account changes", async () => {
    const uploads: (string | null)[] = [];
    let finish!: () => void;
    vi.stubGlobal("fetch", async (_url: string, init: RequestInit) => {
      if (init.method !== "POST") return Response.json({ documents: [] });
      uploads.push(new Headers(init.headers).get("Authorization"));
      await new Promise<void>((resolve) => (finish = resolve));
      return Response.json({}, { status: 202 });
    });
    render(<Documents />);
    const files = [new File(["1"], "one.md"), new File(["2"], "two.md")];
    fireEvent.change(screen.getByLabelText("Files to upload"), { target: { files } });
    await waitFor(() => expect(uploads).toEqual(["Bearer a"]));
    saveSession(auth("b"), { switched: true });
    finish();
    await waitFor(() => expect(screen.queryByText(/Uploading/)).toBeNull());
    expect(uploads).toEqual(["Bearer a"]);
  });

  it("says when an answer was cut off", async () => {
    const frames = [
      { choices: [{ delta: { content: "Half an ans" } }] },
      { choices: [{ delta: {}, finish_reason: "length" }] },
    ].map((frame) => `data: ${JSON.stringify(frame)}\n\n`);
    vi.stubGlobal("fetch", async (url: string) => {
      if (url.endsWith("/completions")) return new Response(`${frames.join("")}data: [DONE]\n\n`);
      return Response.json({ documents: [], providers: [], mock_failure: null });
    });
    render(<Chat />);
    await userEvent.type(screen.getByLabelText("Message"), "Hi{Enter}");
    expect(await screen.findByText(/reached its length limit/)).not.toBeNull();
    expect(screen.getByText("Half an ans")).not.toBeNull();
  });

  it("drops the chat's warning once a document is ready", async () => {
    let loads = 0;
    vi.stubGlobal("fetch", async (url: string) =>
      url.endsWith("/documents")
        ? Response.json({ documents: [{ id: "d", status: ++loads > 1 ? "ready" : "processing" }] })
        : Response.json({ providers: [], mock_failure: null }),
    );
    render(<Chat />);
    await screen.findByText(/No documents are ready/);
    await waitFor(() => expect(screen.queryByText(/No documents are ready/)).toBeNull(), { timeout: 4000 });
  });
});

describe("run steps", () => {
  const step: RunStep = {
    position: 5,
    type: "tool",
    name: "send_email",
    input: null,
    output: { performed: false, reason: null },
    status: "rejected",
    latency_ms: null,
    created_at: "2026-01-01T00:00:00Z",
  };

  it("never says a rejected action ran", () => {
    expect(summarise(step).title).toBe("Did not run send_email");
    expect(summarise({ ...step, status: "completed", output: { performed: true } }).title).toBe("Ran send_email");
  });
});
