import type { TelemetryEvent } from "../types/analysis";

const sessionId =
  typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
    ? crypto.randomUUID()
    : `session-${Date.now()}-${Math.random().toString(16).slice(2)}`;

const queue: TelemetryEvent[] = [];
let flushHandle: number | null = null;

function scheduleFlush() {
  if (flushHandle !== null || typeof window === "undefined") return;
  flushHandle = window.setTimeout(() => {
    flushHandle = null;
    flush();
  }, 500);
}

function flush() {
  if (!queue.length || typeof window === "undefined") return;
  const events = queue.splice(0, queue.length);
  const body = JSON.stringify({ events });

  if (navigator.sendBeacon) {
    const ok = navigator.sendBeacon(
      "/api/telemetry",
      new Blob([body], { type: "application/json" }),
    );
    if (ok) return;
  }

  void fetch("/api/telemetry", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body,
    keepalive: true,
  }).catch(() => {
    // Best effort only.
  });
}

if (typeof window !== "undefined") {
  window.addEventListener("pagehide", flush);
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "hidden") {
      flush();
    }
  });
}

export function track(name: string, payload: Record<string, unknown> = {}) {
  const event: TelemetryEvent = {
    name,
    at: new Date().toISOString(),
    path:
      typeof window === "undefined"
        ? "/"
        : window.location.pathname + window.location.search,
    sessionId,
    payload,
  };

  queue.push(event);
  if (import.meta.env.DEV) {
    console.debug("[track]", event);
  }
  scheduleFlush();
}
