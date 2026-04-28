import { describe, expect, it } from "vitest";

import {
  buildFrameUrl,
  clampFrameIndex,
  formatFrameTime,
  frameBaseForResult,
  getBenchmarkTaskId,
} from "./frame-utils";

describe("frame-utils", () => {
  it("clamps frame indices to the available range", () => {
    expect(clampFrameIndex(-3, 24)).toBe(0);
    expect(clampFrameIndex(12, 24)).toBe(12);
    expect(clampFrameIndex(99, 24)).toBe(24);
  });

  it("resolves frame sources before falling back to framesBase", () => {
    const result = {
      media: {
        frameSources: {
          overlay: "/media/task/frames/overlay",
        },
        framesBase: "/media/task/frames",
      },
    };

    expect(frameBaseForResult(result, "overlay")).toBe(
      "/media/task/frames/overlay",
    );
    expect(frameBaseForResult(result, "input")).toBe(
      "/media/task/frames/input",
    );
  });

  it("builds padded frame urls and falls back to preview images when frame sources are missing", () => {
    const result = {
      metadata: {
        frameCount: 36,
      },
      media: {
        framePad: 4,
        frameExt: "png",
        previewImage: "/media/task/preview.jpg",
        frameSources: {
          corrected_overlay: "/media/task/frames/corrected_overlay",
        },
      },
    };

    expect(buildFrameUrl(result, "corrected_overlay", 7)).toBe(
      "/media/task/frames/corrected_overlay/0007.png",
    );
    expect(buildFrameUrl(result, "corrected_overlay", 200)).toBe(
      "/media/task/frames/corrected_overlay/0035.png",
    );
    expect(buildFrameUrl(result, "input", 2)).toBe("/media/task/preview.jpg");
  });

  it("formats frame time using fps and clamped indices", () => {
    const result = {
      metadata: {
        fps: 12,
        frameCount: 25,
      },
    };

    expect(formatFrameTime(result, 6)).toBe("0.50s");
    expect(formatFrameTime(result, 99)).toBe("2.00s");
    expect(formatFrameTime(null, 6)).toBe("0.00s");
  });

  it("reads benchmark task ids from the current url", () => {
    window.history.replaceState({}, "", "/?benchmarkTask=bench-42");
    expect(getBenchmarkTaskId()).toBe("bench-42");

    window.history.replaceState({}, "", "/");
    expect(getBenchmarkTaskId()).toBe("");
  });
});
