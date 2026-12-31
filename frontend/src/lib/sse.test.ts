import { describe, expect, it, vi } from "vitest";
import { readSSE, SSEParser, StreamIdleError, type SSEEvent } from "./sse";

const parse = (...chunks: string[]) => {
  const parser = new SSEParser();
  return { events: chunks.flatMap((chunk) => parser.push(chunk)), parser };
};

describe("SSEParser", () => {
  it("reads event, data and id", () => {
    expect(parse("id: 7\nevent: step\ndata: {}\n\n").events).toEqual([{ id: "7", event: "step", data: "{}" }]);
  });

  it("gives the same events wherever the input is cut, for every line ending", () => {
    for (const eol of ["\n", "\r\n", "\r"]) {
      const input = ["event: status", 'data: {"a":1}', "", ": ping", "", "data: one", "data: two", "id: 3", "", ""].join(eol);
      const expected: SSEEvent[] = [
        { id: "", event: "status", data: '{"a":1}' },
        { id: "3", event: "message", data: "one\ntwo" },
      ];
      expect(parse(input).events).toEqual(expected);
      expect(parse(...input).events).toEqual(expected);
      for (let cut = 1; cut < input.length; cut++) {
        expect(parse(input.slice(0, cut), input.slice(cut)).events).toEqual(expected);
      }
    }
  });

  it("does not mistake CRLF split across chunks for a blank line", () => {
    expect(parse("data: a\r", "\ndata: b\r", "\n\r", "\n").events).toEqual([{ id: "", event: "message", data: "a\nb" }]);
  });

  it("keeps the last id for later events that have none", () => {
    const { events, parser } = parse("id: 1\ndata: a\n\ndata: b\n\n");
    expect(events.map((event) => event.id)).toEqual(["1", "1"]);
    expect(parser.lastEventId).toBe("1");
  });

  it("discards a frame that was cut off", () => {
    expect(parse("data: whole\n\ndata: cut").events).toHaveLength(1);
  });

  it("ignores comments, unknown fields and events without data, and resets the event name", () => {
    expect(parse(": hi\n\nevent: x\n\nfoo: bar\ndata: a\n\n").events).toEqual([{ id: "", event: "message", data: "a" }]);
  });

  it("strips one leading space only, and a byte order mark", () => {
    expect(parse("\uFEFFdata:  a\n\ndata:b\n\n").events.map((event) => event.data)).toEqual([" a", "b"]);
  });
});

function body(chunks: Uint8Array[], options: { close?: boolean; onCancel?: () => void } = {}) {
  return new ReadableStream<Uint8Array>({
    start(controller) {
      chunks.forEach((chunk) => controller.enqueue(chunk));
      if (options.close ?? true) controller.close();
    },
    cancel: options.onCancel,
  });
}

describe("readSSE", () => {
  it("joins characters whose bytes are split across chunks", async () => {
    const bytes = new TextEncoder().encode("data: naïve 日本\n\n");
    const events = [];
    for await (const event of readSSE(body([...bytes].map((byte) => Uint8Array.of(byte))), 1000)) events.push(event);
    expect(events.map((event) => event.data)).toEqual(["naïve 日本"]);
  });

  it("fails and closes the connection when no bytes arrive", async () => {
    vi.useFakeTimers();
    try {
      const onCancel = vi.fn();
      const result = readSSE(body([], { close: false, onCancel }), 1000).next();
      const expectation = expect(result).rejects.toBeInstanceOf(StreamIdleError);
      await vi.advanceTimersByTimeAsync(1000);
      await expectation;
      expect(onCancel).toHaveBeenCalledOnce();
    } finally {
      vi.useRealTimers();
    }
  });

  it("closes the connection when the reader stops early", async () => {
    const onCancel = vi.fn();
    const bytes = new TextEncoder().encode("data: a\n\n");
    for await (const event of readSSE(body([bytes], { close: false, onCancel }), 1000)) {
      expect(event.data).toBe("a");
      break;
    }
    expect(onCancel).toHaveBeenCalledOnce();
  });
});
