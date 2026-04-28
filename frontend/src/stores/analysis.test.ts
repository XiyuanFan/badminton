import { createPinia, setActivePinia } from "pinia";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { fetchBenchmarkTask } from "../api/tasks";
import { track } from "../lib/analytics";
import type { TaskPayload } from "../types/analysis";
import { useAnalysisStore } from "./analysis";

vi.mock("../api/tasks", () => ({
  createTask: vi.fn(),
  fetchBenchmarkTask: vi.fn(),
  fetchTask: vi.fn(),
  sendChatMessage: vi.fn(),
}));

vi.mock("../lib/analytics", () => ({
  track: vi.fn(),
}));

const benchmarkPayload: TaskPayload = {
  id: "bench-123",
  filename: "bench-123.mp4",
  status: "completed",
  stage: "completed",
  progress: 1,
  message: "ready",
  error: null,
  debug: null,
  chatHistory: [],
  createdAt: "2026-04-10T00:00:00Z",
  updatedAt: "2026-04-10T00:00:00Z",
  result: {
    metadata: {
      fps: 12,
      frameCount: 24,
      width: 1280,
      height: 720,
    },
    media: {
      framePad: 4,
      frameSources: {
        corrected_overlay: "/media/bench-123/frames/corrected_overlay",
      },
      previewImage: "/media/bench-123/preview.jpg",
    },
    analysis: {
      overview: {
        dominantSide: "right",
        summary: "Overall summary",
        topFindings: ["keep racket up"],
        poseMode: "3d",
      },
      segments: [
        {
          id: "seg-1",
          label: "Preparation",
          confidenceText: "High",
          startFrame: 0,
          endFrame: 8,
          startTime: 0,
          endTime: 0.66,
          metrics: [],
          deviations: [],
          risks: [],
          suggestions: [],
          keyFrames: [
            {
              label: "ready",
              frameIndex: 0,
              note: "ready",
              imageUrl: "/frames/0000.jpg",
            },
            {
              label: "contact",
              frameIndex: 4,
              note: "contact",
              imageUrl: "/frames/0004.jpg",
            },
          ],
        },
        {
          id: "seg-2",
          label: "Recovery",
          confidenceText: "Medium",
          startFrame: 9,
          endFrame: 23,
          startTime: 0.75,
          endTime: 1.91,
          metrics: [],
          deviations: [],
          risks: [],
          suggestions: [],
          keyFrames: [
            {
              label: "landing",
              frameIndex: 12,
              note: "landing",
              imageUrl: "/frames/0012.jpg",
            },
            {
              label: "recover",
              frameIndex: 18,
              note: "recover",
              imageUrl: "/frames/0018.jpg",
            },
          ],
        },
      ],
    },
  },
};

describe("analysis store", () => {
  beforeEach(() => {
    setActivePinia(createPinia());
    vi.clearAllMocks();
    vi.stubGlobal(
      "Image",
      class {
        decoding = "async";
        src = "";
      },
    );
    vi.stubGlobal("requestAnimationFrame", (callback: FrameRequestCallback) => {
      callback(16);
      return 1;
    });
    window.history.replaceState({}, "", "/");
    window.__benchmarkReady = false;
    window.__benchmarkReadyAt = 0;
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("loads benchmark data and marks the app as ready", async () => {
    const store = useAnalysisStore();
    vi.mocked(fetchBenchmarkTask).mockResolvedValue(benchmarkPayload);
    window.history.replaceState({}, "", "/?benchmarkTask=bench-123");

    await store.initializeApp();

    expect(fetchBenchmarkTask).toHaveBeenCalledWith("bench-123");
    expect(store.task?.id).toBe("bench-123");
    expect(store.selectedSegmentId).toBe("seg-1");
    expect(store.chatMessages).toEqual([
      { role: "assistant", content: "Overall summary" },
    ]);
    expect(window.__benchmarkReady).toBe(true);
    expect(window.__benchmarkReadyAt).toBeGreaterThanOrEqual(0);
    expect(track).toHaveBeenCalledWith("benchmark_loaded", {
      taskId: "bench-123",
      frameCount: 24,
    });
  });

  it("selects segments and jumps to their key frames", () => {
    const store = useAnalysisStore();
    store.task = benchmarkPayload;

    store.selectSegment("seg-2", "timeline");

    expect(store.selectedSegmentId).toBe("seg-2");
    expect(store.currentFrame).toBe(18);
    expect(store.currentSegment?.id).toBe("seg-2");
    expect(track).toHaveBeenCalledWith("segment_selected", {
      segmentId: "seg-2",
      source: "timeline",
    });
  });

  it("resets transient state back to the initial values", () => {
    const store = useAnalysisStore();
    store.task = benchmarkPayload;
    store.currentFrame = 10;
    store.chatInput = "How do I improve?";
    store.chatMessages = [{ role: "assistant", content: "Keep balance." }];
    store.selectedSegmentId = "seg-2";
    store.errorMessage = "temporary error";

    store.resetTask();

    expect(store.task).toBeNull();
    expect(store.currentFrame).toBe(0);
    expect(store.chatInput).toBe("");
    expect(store.chatMessages).toEqual([]);
    expect(store.selectedSegmentId).toBe("");
    expect(store.errorMessage).toBe("");
    expect(track).toHaveBeenCalledWith("analysis_reset");
  });
});
