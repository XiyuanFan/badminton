import { computed, ref, watch } from "vue";
import { defineStore } from "pinia";

import {
  createTask,
  fetchBenchmarkTask,
  fetchTask,
  sendChatMessage,
} from "../api/tasks";
import { track } from "../lib/analytics";
import {
  FRAME_PRELOAD_RADIUS_IDLE,
  buildFrameUrl,
  clampFrameIndex,
  formatFrameTime,
  getBenchmarkTaskId,
} from "../lib/frame-utils";
import type {
  AnalysisSegment,
  ChatHistoryMessage,
  CompareMode,
  FrameMode,
  SectionKey,
  SelectOption,
  StageItem,
  TaskPayload,
  TimelineMarker,
  TimelineSegment,
  VideoCard,
} from "../types/analysis";

const defaultFrameModes: SelectOption<FrameMode>[] = [
  { key: "overlay", label: "Overlay" },
  { key: "stick", label: "Stick" },
  { key: "corrected", label: "Corrected Stick" },
  { key: "corrected_overlay", label: "Corrected Overlay" },
];

const defaultCompareModes: SelectOption<CompareMode>[] = [
  { key: "overlay", label: "原始 vs Overlay" },
  { key: "corrected", label: "原始 vs Coach-Guided" },
];

const defaultSectionState = (): Record<SectionKey, boolean> => ({
  videos: false,
  analysis: false,
  chat: false,
});

const stageOrder = [
  ["preparing", "上传与抽帧"],
  ["estimating_pose", "2D 姿态"],
  ["lifting_3d", "3D 重建"],
  ["analyzing", "动作分析"],
  ["rendering", "生成结果"],
] as const;

export const useAnalysisStore = defineStore("analysis", () => {
  const selectedFile = ref<File | null>(null);
  const uploading = ref(false);
  const uploadProgress = ref(0);
  const task = ref<TaskPayload | null>(null);
  const errorMessage = ref("");
  const currentFrame = ref(0);
  const frameMode = ref<FrameMode>("corrected_overlay");
  const chatInput = ref("");
  const chatMessages = ref<ChatHistoryMessage[]>([]);
  const chatSending = ref(false);
  const selectedSegmentId = ref("");
  const lastChatSource = ref("local");
  const lastChatError = ref("");
  const videoErrorMap = ref<Record<string, boolean>>({});
  const sectionExpanded = ref<Record<SectionKey, boolean>>(
    defaultSectionState(),
  );
  const sectionMounted = ref<Record<SectionKey, boolean>>(
    defaultSectionState(),
  );

  const frameModes = ref(defaultFrameModes);
  const compareModes = ref(defaultCompareModes);
  const compareRateOptions = ref([0.5, 1, 1.5, 2]);

  const framePreloadCache = new Set<string>();
  let pollHandle: number | null = null;
  let lastCompletedTaskId = "";

  const hasResult = computed(() =>
    Boolean(
      task.value && task.value.status === "completed" && task.value.result,
    ),
  );
  const taskRunning = computed(() =>
    Boolean(task.value && task.value.status === "running"),
  );
  const result = computed(() => task.value?.result || null);
  const segments = computed<AnalysisSegment[]>(
    () => result.value?.analysis?.segments || [],
  );
  const selectedSegment = computed<AnalysisSegment | null>(
    () =>
      segments.value.find((item) => item.id === selectedSegmentId.value) ||
      segments.value[0] ||
      null,
  );
  const currentSegment = computed<AnalysisSegment | null>(
    () =>
      segments.value.find(
        (item) =>
          item.startFrame <= currentFrame.value &&
          item.endFrame >= currentFrame.value,
      ) || null,
  );
  const timelineSegments = computed<TimelineSegment[]>(() =>
    segments.value.map((segment) => {
      const max = Math.max(maxFrameIndex.value, 1);
      return {
        ...segment,
        left: (segment.startFrame / max) * 100,
        width: ((segment.endFrame - segment.startFrame + 1) / (max + 1)) * 100,
      };
    }),
  );
  const timelineMarkers = computed<TimelineMarker[]>(() =>
    segments.value.flatMap((segment) =>
      (segment.keyFrames || []).map((frame) => ({
        id: `${segment.id}-${frame.label}-${frame.frameIndex}`,
        segmentId: segment.id,
        segmentLabel: segment.label,
        frameIndex: frame.frameIndex,
        label: frame.label,
      })),
    ),
  );
  const maxFrameIndex = computed(() =>
    Math.max((result.value?.metadata?.frameCount || 1) - 1, 0),
  );
  const paddedFrame = computed(() =>
    String(currentFrame.value).padStart(
      result.value?.media?.framePad || 6,
      "0",
    ),
  );
  const currentFrameSrc = computed(() =>
    buildFrameUrl(result.value, frameMode.value, currentFrame.value),
  );
  const currentTimeText = computed(() =>
    formatFrameTime(result.value, currentFrame.value),
  );
  const totalTimeText = computed(() =>
    formatFrameTime(result.value, maxFrameIndex.value),
  );
  const middleTimeText = computed(() =>
    formatFrameTime(result.value, Math.round(maxFrameIndex.value * 0.5)),
  );
  const playheadStyle = computed(() => {
    const ratio =
      maxFrameIndex.value <= 0
        ? 0
        : (currentFrame.value / maxFrameIndex.value) * 100;
    return { left: `${Math.max(0, Math.min(100, ratio))}%` };
  });
  const stageTitle = computed(() => {
    const map = Object.fromEntries(stageOrder);
    if (!task.value) return "等待任务";
    return map[task.value.stage] || "准备中";
  });
  const stageStatusText = computed(() => {
    if (!task.value) return "未开始";
    if (task.value.status === "failed") return "失败";
    if (task.value.status === "completed") return "完成";
    return "处理中";
  });
  const stageItems = computed<StageItem[]>(() => {
    if (!task.value) {
      return stageOrder.map(([key, label]) => ({
        key,
        label,
        state: "idle",
        stateText: "等待",
      }));
    }
    const activeIndex = stageOrder.findIndex(
      ([key]) => key === task.value?.stage,
    );
    return stageOrder.map(([key, label], index) => {
      let state: StageItem["state"] = "idle";
      let stateText = "等待";
      if (task.value?.status === "failed" && key === task.value.stage) {
        state = "error";
        stateText = "失败";
      } else if (index < activeIndex || task.value?.status === "completed") {
        state = "done";
        stateText = "完成";
      } else if (index === activeIndex) {
        state = "active";
        stateText = "处理中";
      }
      return { key, label, state, stateText };
    });
  });
  const videoCards = computed<VideoCard[]>(() => {
    if (!result.value) return [];
    return [
      {
        key: "input",
        kicker: "原始视频",
        title: "标准化输入视频",
        src: result.value.media.inputVideo || "",
      },
      {
        key: "overlay",
        kicker: "姿态叠加",
        title: "Overlay 对比视频",
        src: result.value.media.overlayVideo || "",
      },
      {
        key: "stick",
        kicker: "骨架视图",
        title: "Stick Figure 视频",
        src: result.value.media.stickVideo || "",
      },
      {
        key: "corrected-overlay",
        kicker: "纠正对照",
        title: "纠正叠加视频",
        src:
          result.value.media.correctedOverlayVideo ||
          result.value.media.correctedVideo ||
          "",
      },
      {
        key: "corrected-stick",
        kicker: "纠正骨架",
        title: "纠正火柴人视频",
        src:
          result.value.media.correctedStickVideo ||
          result.value.media.correctedVideo ||
          "",
      },
    ].filter((item) => Boolean(item.src));
  });
  const chatSourceLabel = computed(() => {
    if (lastChatSource.value === "openai") return "OpenAI Coach";
    if (lastChatSource.value === "kimi") return "Kimi Coach";
    if (lastChatError.value) return "Local Coach (fallback)";
    return "Local Coach";
  });

  function formatFileSize(size?: number | null) {
    if (size === null || size === undefined) return "";
    return `${(size / (1024 * 1024)).toFixed(1)} MB`;
  }

  function preloadImage(url: string) {
    if (!url || framePreloadCache.has(url)) return;
    const image = new Image();
    image.decoding = "async";
    image.src = url;
    framePreloadCache.add(url);
  }

  function preloadStudioFrames(centerFrame: number) {
    if (!result.value) return;
    const frames = new Set([clampFrameIndex(centerFrame, maxFrameIndex.value)]);
    for (let offset = 1; offset <= FRAME_PRELOAD_RADIUS_IDLE; offset += 1) {
      frames.add(clampFrameIndex(centerFrame + offset, maxFrameIndex.value));
      frames.add(clampFrameIndex(centerFrame - offset, maxFrameIndex.value));
    }
    frames.forEach((frameIndex) => {
      preloadImage(buildFrameUrl(result.value, frameMode.value, frameIndex));
    });
  }

  function stopPolling() {
    if (pollHandle !== null) {
      window.clearInterval(pollHandle);
      pollHandle = null;
    }
  }

  function resetDeferredSections() {
    sectionExpanded.value = defaultSectionState();
    sectionMounted.value = defaultSectionState();
  }

  function hydrateCompletedTask(payload: TaskPayload) {
    task.value = payload;
    currentFrame.value = 0;
    frameMode.value = "corrected_overlay";
    selectedSegmentId.value =
      selectedSegmentId.value ||
      payload.result?.analysis?.segments?.[0]?.id ||
      "";
    videoErrorMap.value = {};
    preloadStudioFrames(0);
    if (
      !chatMessages.value.length &&
      payload.result?.analysis?.overview?.summary
    ) {
      chatMessages.value = [
        {
          role: "assistant",
          content: payload.result.analysis.overview.summary,
        },
      ];
    }
  }

  function handleFileChange(file: File | null) {
    selectedFile.value = file;
    errorMessage.value = "";
    if (file) {
      track("video_selected", {
        fileName: file.name,
        fileSize: file.size,
        fileType: file.type || "unknown",
      });
    }
  }

  function setFrameMode(mode: FrameMode) {
    if (frameMode.value === mode) return;
    frameMode.value = mode;
    track("frame_mode_changed", { mode });
  }

  function toggleSection(sectionKey: SectionKey) {
    sectionExpanded.value[sectionKey] = !sectionExpanded.value[sectionKey];
    if (sectionExpanded.value[sectionKey]) {
      sectionMounted.value[sectionKey] = true;
    }
    track("section_toggled", {
      section: sectionKey,
      expanded: sectionExpanded.value[sectionKey],
    });
  }

  function resetTask() {
    selectedFile.value = null;
    uploading.value = false;
    uploadProgress.value = 0;
    task.value = null;
    errorMessage.value = "";
    currentFrame.value = 0;
    frameMode.value = "corrected_overlay";
    chatInput.value = "";
    chatMessages.value = [];
    chatSending.value = false;
    selectedSegmentId.value = "";
    lastChatSource.value = "local";
    lastChatError.value = "";
    videoErrorMap.value = {};
    framePreloadCache.clear();
    resetDeferredSections();
    stopPolling();
    track("analysis_reset");
  }

  async function submitAnalysis() {
    if (!selectedFile.value || uploading.value) return;
    uploading.value = true;
    uploadProgress.value = 0;
    errorMessage.value = "";
    videoErrorMap.value = {};
    framePreloadCache.clear();
    chatMessages.value = [];
    lastChatSource.value = "local";
    lastChatError.value = "";
    resetDeferredSections();

    track("analysis_submitted", {
      fileName: selectedFile.value.name,
      fileSize: selectedFile.value.size,
      fileType: selectedFile.value.type || "unknown",
    });

    try {
      const payload = await createTask(selectedFile.value, (progress) => {
        uploadProgress.value = progress;
      });
      task.value = payload;
      uploadProgress.value = 100;
      startPolling();
    } catch (error) {
      errorMessage.value =
        error instanceof Error ? error.message : String(error);
      track("analysis_submit_failed", { message: errorMessage.value });
    } finally {
      uploading.value = false;
    }
  }

  async function fetchTaskStatus() {
    if (!task.value?.id) return;
    try {
      const payload = await fetchTask(task.value.id);
      task.value = payload;
      if (payload.status === "completed") {
        stopPolling();
        if (lastCompletedTaskId !== payload.id) {
          lastCompletedTaskId = payload.id;
          track("analysis_completed", {
            taskId: payload.id,
            frameCount: payload.result?.metadata?.frameCount,
            fps: payload.result?.metadata?.fps,
            segments: payload.result?.analysis?.segments?.length || 0,
          });
        }
        hydrateCompletedTask(payload);
      } else if (payload.status === "failed") {
        stopPolling();
        errorMessage.value = payload.error || "分析失败";
        track("analysis_failed", {
          taskId: payload.id,
          message: errorMessage.value,
        });
      }
    } catch (error) {
      stopPolling();
      errorMessage.value =
        error instanceof Error ? error.message : String(error);
    }
  }

  function startPolling() {
    stopPolling();
    void fetchTaskStatus();
    pollHandle = window.setInterval(() => {
      void fetchTaskStatus();
    }, 1800);
  }

  function jumpToFrame(frameIndex: number, source = "manual") {
    currentFrame.value = clampFrameIndex(frameIndex, maxFrameIndex.value);
    if (source !== "playback") {
      track("frame_jumped", {
        source,
        frameIndex: currentFrame.value,
      });
    }
  }

  function selectSegment(segmentId: string, source = "manual") {
    selectedSegmentId.value = segmentId;
    const segment = segments.value.find((item) => item.id === segmentId);
    if (segment) {
      jumpToFrame(
        segment.keyFrames?.[1]?.frameIndex ?? segment.startFrame,
        source,
      );
    }
    track("segment_selected", { segmentId, source });
  }

  function handleVideoError(key: string) {
    videoErrorMap.value = {
      ...videoErrorMap.value,
      [key]: true,
    };
    track("video_decode_failed", { videoKey: key });
  }

  async function sendChat() {
    if (!chatInput.value.trim() || chatSending.value || !task.value?.id) return;
    const question = chatInput.value.trim();
    chatMessages.value.push({ role: "user", content: question });
    chatInput.value = "";
    chatSending.value = true;
    track("chat_submitted", {
      taskId: task.value.id,
      segmentId: selectedSegmentId.value || null,
      questionLength: question.length,
    });
    try {
      const payload = await sendChatMessage(
        task.value.id,
        question,
        selectedSegmentId.value || null,
      );
      lastChatSource.value = payload.message.source;
      lastChatError.value = payload.message.providerError || "";
      chatMessages.value.push({
        role: "assistant",
        content: payload.message.answer,
      });
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      chatMessages.value.push({
        role: "assistant",
        content: `问答失败：${message}`,
      });
      track("chat_failed", { message });
    } finally {
      chatSending.value = false;
    }
  }

  async function initializeApp() {
    track("page_view", { benchmark: Boolean(getBenchmarkTaskId()) });
    const benchmarkTaskId = getBenchmarkTaskId();
    if (!benchmarkTaskId) {
      window.__benchmarkReadyAt = performance.now();
      window.__benchmarkReady = true;
      return;
    }

    try {
      const payload = await fetchBenchmarkTask(benchmarkTaskId);
      hydrateCompletedTask(payload);
      task.value = payload;
      errorMessage.value = "";
      track("benchmark_loaded", {
        taskId: payload.id,
        frameCount: payload.result?.metadata?.frameCount,
      });
    } catch (error) {
      errorMessage.value =
        error instanceof Error ? error.message : String(error);
    } finally {
      window.requestAnimationFrame(() => {
        window.__benchmarkReadyAt = performance.now();
        window.__benchmarkReady = true;
      });
    }
  }

  watch(currentFrame, (frameIndex) => {
    const normalizedFrame = clampFrameIndex(frameIndex, maxFrameIndex.value);
    if (normalizedFrame !== frameIndex) {
      currentFrame.value = normalizedFrame;
      return;
    }
    const hit = segments.value.find(
      (item) =>
        item.startFrame <= normalizedFrame && item.endFrame >= normalizedFrame,
    );
    if (hit && hit.id !== selectedSegmentId.value) {
      selectedSegmentId.value = hit.id;
    }
    preloadStudioFrames(normalizedFrame);
  });

  watch(frameMode, () => {
    preloadStudioFrames(currentFrame.value);
  });

  return {
    selectedFile,
    uploading,
    uploadProgress,
    task,
    errorMessage,
    currentFrame,
    frameMode,
    chatInput,
    chatMessages,
    chatSending,
    selectedSegmentId,
    lastChatSource,
    lastChatError,
    videoErrorMap,
    sectionExpanded,
    sectionMounted,
    frameModes,
    compareModes,
    compareRateOptions,
    hasResult,
    taskRunning,
    result,
    segments,
    selectedSegment,
    currentSegment,
    timelineSegments,
    timelineMarkers,
    maxFrameIndex,
    paddedFrame,
    currentFrameSrc,
    currentTimeText,
    totalTimeText,
    middleTimeText,
    playheadStyle,
    stageTitle,
    stageStatusText,
    stageItems,
    videoCards,
    chatSourceLabel,
    formatFileSize,
    handleFileChange,
    setFrameMode,
    toggleSection,
    resetTask,
    submitAnalysis,
    fetchTaskStatus,
    startPolling,
    stopPolling,
    jumpToFrame,
    selectSegment,
    handleVideoError,
    sendChat,
    initializeApp,
  };
});
