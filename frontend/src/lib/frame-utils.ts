export const PLAYBACK_EMIT_INTERVAL = 120;
export const FRAME_PRELOAD_RADIUS_IDLE = 2;
export const FRAME_PRELOAD_RADIUS_PLAYING = 6;
const SUPPORTED_FRAME_EXTENSIONS = new Set(["jpg", "png"]);

export function clampFrameIndex(frameIndex: number, maxFrameIndex: number) {
  const safeMax = Math.max(Number(maxFrameIndex) || 0, 0);
  return Math.max(0, Math.min(safeMax, Number(frameIndex) || 0));
}

export function frameBaseForResult(
  result:
    | { media?: { frameSources?: Record<string, string>; framesBase?: string } }
    | null
    | undefined,
  kind: string,
) {
  if (!result?.media) return "";
  const frameSources = result.media.frameSources || {};
  if (frameSources[kind]) return frameSources[kind];
  const base = result.media.framesBase;
  return base ? `${base}/${kind}` : "";
}

export function buildFrameUrl(
  result:
    | {
        metadata?: { frameCount?: number };
        media?: {
          previewImage?: string;
          framePad?: number;
          frameExt?: string;
          frameSources?: Record<string, string>;
          framesBase?: string;
        };
      }
    | null
    | undefined,
  kind: string,
  frameIndex = 0,
) {
  if (!result?.media) return "";
  const base = frameBaseForResult(result, kind);
  if (!base) {
    return result.media.previewImage || "";
  }
  const maxFrameIndex = Math.max((result.metadata?.frameCount || 1) - 1, 0);
  const frameNumber = clampFrameIndex(frameIndex, maxFrameIndex);
  const filename = String(frameNumber).padStart(
    result.media.framePad || 6,
    "0",
  );
  const rawExt = (result.media.frameExt || "jpg").toString().toLowerCase();
  const frameExt = SUPPORTED_FRAME_EXTENSIONS.has(rawExt)
    ? rawExt
    : "jpg";
  return `${base}/${filename}.${frameExt}`;
}

export function formatFrameTime(
  result:
    | { metadata?: { fps?: number; frameCount?: number } }
    | null
    | undefined,
  frameIndex: number,
) {
  if (!result?.metadata) return "0.00s";
  const fps = Math.max(Number(result.metadata.fps) || 1, 1);
  const maxFrameIndex = Math.max((result.metadata.frameCount || 1) - 1, 0);
  const normalizedFrame = clampFrameIndex(frameIndex, maxFrameIndex);
  return `${(normalizedFrame / fps).toFixed(2)}s`;
}

export function getBenchmarkTaskId() {
  if (typeof window === "undefined") return "";
  return new URLSearchParams(window.location.search).get("benchmarkTask") || "";
}
