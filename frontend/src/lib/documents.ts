import type { DocumentInfo } from "./types";

// Fits within the API's per-minute request limit.
const POLL_MS = 2_500;

export const isPending = (document: DocumentInfo) => document.status === "queued" || document.status === "processing";

/** Polls only while something is still being indexed. */
export const pollDocuments = (documents: DocumentInfo[]) => (documents.some(isPending) ? POLL_MS : null);
