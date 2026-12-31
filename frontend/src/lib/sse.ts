export interface SSEEvent {
  event: string;
  data: string;
  id: string;
}

/**
 * Incremental Server-Sent Events parser, following the WHATWG event-stream rules.
 *
 * Input may be cut anywhere, including between the CR and LF of one line ending. An event is
 * dispatched only at its blank line, so a frame cut off by a dropped connection is discarded.
 */
export class SSEParser {
  /** Persists between events, and is what a reconnect sends as Last-Event-ID. */
  lastEventId = "";

  private buffer = "";
  private skipLineFeed = false;
  private atStart = true;
  private event = "";
  private data: string[] = [];

  push(input: string): SSEEvent[] {
    if (input === "") return [];
    if (this.atStart) {
      this.atStart = false;
      if (input.startsWith("\uFEFF")) input = input.slice(1);
    }
    if (this.skipLineFeed && input !== "") {
      this.skipLineFeed = false;
      if (input.startsWith("\n")) input = input.slice(1);
    }

    this.buffer += input;
    const events: SSEEvent[] = [];
    let start = 0;
    for (let i = 0; i < this.buffer.length; i++) {
      const char = this.buffer[i];
      if (char !== "\n" && char !== "\r") continue;
      const line = this.buffer.slice(start, i);
      if (char === "\r") {
        if (i + 1 === this.buffer.length) this.skipLineFeed = true;
        else if (this.buffer[i + 1] === "\n") i++;
      }
      start = i + 1;
      const event = this.line(line);
      if (event) events.push(event);
    }
    this.buffer = this.buffer.slice(start);
    return events;
  }

  private line(line: string): SSEEvent | null {
    if (line === "") return this.dispatch();
    const colon = line.indexOf(":");
    if (colon === 0) return null;
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);

    if (field === "event") this.event = value;
    else if (field === "data") this.data.push(value);
    else if (field === "id" && !value.includes("\0")) this.lastEventId = value;
    return null;
  }

  private dispatch(): SSEEvent | null {
    const { event, data } = this;
    this.event = "";
    this.data = [];
    if (data.length === 0) return null;
    return { event: event || "message", data: data.join("\n"), id: this.lastEventId };
  }
}

export class StreamIdleError extends Error {
  constructor() {
    super("The connection went silent.");
    this.name = "StreamIdleError";
  }
}

/**
 * Reads a response body as SSE. Any bytes, including heartbeat comments, reset the idle timer:
 * a half-open TCP connection otherwise looks identical to a quiet but healthy one. `onBytes` runs
 * for the same reason: a quiet stream is still connected.
 */
export async function* readSSE(
  body: ReadableStream<Uint8Array>,
  idleTimeoutMs: number,
  onBytes?: () => void,
): AsyncGenerator<SSEEvent, void, void> {
  const reader = body.getReader();
  const decoder = new TextDecoder("utf-8", { ignoreBOM: true });
  const parser = new SSEParser();
  try {
    while (true) {
      const { done, value } = await withTimeout(reader.read(), idleTimeoutMs);
      if (done) return;
      onBytes?.();
      yield* parser.push(decoder.decode(value, { stream: true }));
    }
  } finally {
    // Cancelling closes the connection, so the backend can stop the upstream call.
    await reader.cancel().catch(() => undefined);
  }
}

function withTimeout<T>(promise: Promise<T>, ms: number): Promise<T> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new StreamIdleError()), ms);
    promise.then(resolve, reject).finally(() => clearTimeout(timer));
  });
}
