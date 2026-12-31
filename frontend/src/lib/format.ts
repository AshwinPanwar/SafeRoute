export function formatMs(ms: number | null | undefined): string {
  if (ms == null) return "–";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  if (ms < 60_000) return `${(ms / 1000).toFixed(ms < 10_000 ? 2 : 1)} s`;
  const seconds = Math.round(ms / 1000);
  return `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
}

/** Keeps small amounts visible: rounding $0.00004 to $0.00 would claim that it was free. */
export function formatCost(usd: number | null | undefined): string {
  if (usd == null) return "–";
  if (usd === 0) return "$0";
  if (usd < 0.000001) return "<$0.000001";
  if (usd < 0.01) return `$${Number(usd.toPrecision(2)).toFixed(6).replace(/0+$/, "")}`;
  return `$${usd.toFixed(usd < 1 ? 3 : 2)}`;
}

export function formatCount(value: number): string {
  return value.toLocaleString("en-US");
}

export function formatPercent(ratio: number | null | undefined): string {
  if (ratio == null) return "–";
  const percent = ratio * 100;
  // Never round a run with failures up to 100%.
  if (percent > 99.9 && percent < 100) return "99.9%";
  return `${Number(percent.toFixed(1))}%`;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}

export function formatDateTime(iso: string): string {
  return new Date(iso).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function formatTime(iso: string): string {
  return new Date(iso).toLocaleTimeString(undefined, {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function formatDuration(ms: number): string {
  const minutes = Math.max(0, Math.round(ms / 60_000));
  if (minutes < 1) return "less than a minute";
  if (minutes < 60) return `${minutes} min`;
  const hours = Math.floor(minutes / 60);
  return minutes % 60 === 0 ? `${hours} h` : `${hours} h ${minutes % 60} min`;
}

const REASONS: Record<string, string> = {
  bad_request: "Bad request (400)",
  context_length: "Prompt too long",
  auth: "Authentication failed",
  rate_limited: "Rate limited (429)",
  server_error: "Server error (5xx)",
  connection: "Connection failed",
  watchdog_timeout: "Watchdog timeout",
  deadline: "Request deadline reached",
  circuit_open: "Circuit open",
  misconfigured: "Misconfigured",
  cooldown: "Cooling down",
  rate_budget: "Rate budget used up",
  context_too_small: "Context window too small",
  tools_unsupported: "Cannot use tools",
};

export function reasonLabel(reason: string | null | undefined): string {
  if (!reason) return "Unknown reason";
  return REASONS[reason] ?? reason.replaceAll("_", " ");
}

// Controls other than tab and newline, format characters, everything Unicode says to draw as
// nothing (variation selectors, Hangul fillers and so on), and every space or line break that only
// looks like the ordinary one. U+2800 is a blank Braille pattern.
const INVISIBLE =
  /(?! )[\u0000-\u0008\u000B-\u001F\u007F-\u009F\u2800\p{Cf}\p{Default_Ignorable_Code_Point}\p{Z}]/gu;

/**
 * Makes hidden characters visible. A reviewer approves exactly what will be sent, so text that a
 * right-to-left override or a zero-width character would disguise has to be shown for what it is.
 */
export function revealInvisible(text: string): string {
  return text.replace(
    INVISIBLE,
    (char) => `⟨U+${char.codePointAt(0)!.toString(16).toUpperCase().padStart(4, "0")}⟩`,
  );
}
