const { createApp } = Vue;

function getBenchmarkTaskId() {
  if (typeof window === "undefined") return "";
  return new URLSearchParams(window.location.search).get("benchmarkTask") || "";
}

async function fetchBenchmarkTask(taskId) {
  const response = await fetch(`/api/benchmark/task/${taskId}`);
  if (!response.ok) {
    throw new Error(`benchmark task ${taskId} not found`);
  }
  return response.json();
}

createApp({
  data() {
    return {
      selectedFile: null,
      uploading: false,
      uploadProgress: 0,
      task: null,
      pollHandle: null,
      errorMessage: "",
      currentFrame: 0,
      frameMode: "corrected_overlay",
      compareMode: "corrected",
      comparePlaying: false,
      comparePlaybackRate: 1,
      compareRateOptions: [0.5, 1, 1.5, 2],
      compareAnimationHandle: null,
      compareLastTickAt: 0,
      chatInput: "",
      chatMessages: [],
      chatSending: false,
      selectedSegmentId: "",
      lastChatSource: "local",
      lastChatError: "",
      videoErrorMap: {},
      frameModes: [
        { key: "overlay", label: "Overlay" },
        { key: "stick", label: "Stick" },
        { key: "corrected", label: "Corrected Stick" },
        { key: "corrected_overlay", label: "Corrected Overlay" },
      ],
      compareModes: [
        { key: "overlay", label: "原始 vs Overlay" },
        { key: "corrected", label: "原始 vs Coach-Guided" },
      ],
      stageOrder: [
        ["preparing", "上传与抽帧"],
        ["estimating_pose", "2D 姿态"],
        ["lifting_3d", "3D 重建"],
        ["analyzing", "动作分析"],
        ["rendering", "生成结果"],
      ],
    };
  },
  computed: {
    hasResult() {
      return this.task && this.task.status === "completed" && this.task.result;
    },
    taskRunning() {
      return this.task && this.task.status === "running";
    },
    result() {
      return this.task?.result || null;
    },
    segments() {
      return this.result?.analysis?.segments || [];
    },
    selectedSegment() {
      return this.segments.find((item) => item.id === this.selectedSegmentId) || this.segments[0] || null;
    },
    currentSegment() {
      return this.segments.find((item) => item.startFrame <= this.currentFrame && item.endFrame >= this.currentFrame) || null;
    },
    timelineSegments() {
      return this.segments.map((segment) => {
        const max = Math.max(this.maxFrameIndex, 1);
        const left = (segment.startFrame / max) * 100;
        const width = ((segment.endFrame - segment.startFrame + 1) / (max + 1)) * 100;
        return {
          ...segment,
          left,
          width,
        };
      });
    },
    timelineMarkers() {
      return this.segments.flatMap((segment) =>
        (segment.keyFrames || []).map((frame) => ({
          id: `${segment.id}-${frame.label}-${frame.frameIndex}`,
          segmentId: segment.id,
          segmentLabel: segment.label,
          frameIndex: frame.frameIndex,
          label: frame.label,
        })),
      );
    },
    playheadStyle() {
      const ratio = this.maxFrameIndex <= 0 ? 0 : (this.currentFrame / this.maxFrameIndex) * 100;
      return { left: `${Math.max(0, Math.min(100, ratio))}%` };
    },
    comparisonFrameKey() {
      return this.compareMode === "corrected" ? "corrected_overlay" : "overlay";
    },
    comparisonVideoTitle() {
      return this.compareMode === "corrected" ? "纠正叠加帧" : "Overlay 叠加帧";
    },
    comparisonCaption() {
      return this.compareMode === "corrected"
        ? "同步对比改为逐帧回放，直接使用分析结果帧序列，规避浏览器对 mp4 编码的兼容性限制。"
        : "原视频与骨架叠加结果按同一帧号联动，可直接观察识别结果与真实动作的对应关系。";
    },
    compareStatusText() {
      return this.comparePlaying ? "逐帧播放中" : "逐帧已暂停";
    },
    syncTimeLabel() {
      return `${this.currentTimeText} / ${this.totalTimeText}`;
    },
    stageTitle() {
      const map = Object.fromEntries(this.stageOrder);
      if (!this.task) return "等待任务";
      return map[this.task.stage] || "准备中";
    },
    stageStatusText() {
      if (!this.task) return "未开始";
      if (this.task.status === "failed") return "失败";
      if (this.task.status === "completed") return "完成";
      return "处理中";
    },
    stageItems() {
      if (!this.task) {
        return this.stageOrder.map(([key, label]) => ({ key, label, state: "idle", stateText: "等待" }));
      }
      const activeIndex = this.stageOrder.findIndex(([key]) => key === this.task.stage);
      return this.stageOrder.map(([key, label], index) => {
        let state = "idle";
        let stateText = "等待";
        if (this.task.status === "failed" && key === this.task.stage) {
          state = "error";
          stateText = "失败";
        } else if (index < activeIndex || this.task.status === "completed") {
          state = "done";
          stateText = "完成";
        } else if (index === activeIndex) {
          state = "active";
          stateText = "处理中";
        }
        return { key, label, state, stateText };
      });
    },
    videoCards() {
      if (!this.result) return [];
      return [
        { key: "input", kicker: "原始视频", title: "标准化输入视频", src: this.result.media.inputVideo },
        { key: "overlay", kicker: "姿态叠加", title: "Overlay 对比视频", src: this.result.media.overlayVideo },
        { key: "stick", kicker: "骨架视图", title: "Stick Figure 视频", src: this.result.media.stickVideo },
        { key: "corrected-overlay", kicker: "纠正对照", title: "纠正叠加视频", src: this.result.media.correctedOverlayVideo || this.result.media.correctedVideo },
        { key: "corrected-stick", kicker: "纠正骨架", title: "纠正火柴人视频", src: this.result.media.correctedStickVideo || this.result.media.correctedVideo },
      ].filter((item) => Boolean(item.src));
    },
    maxFrameIndex() {
      return Math.max((this.result?.metadata?.frameCount || 1) - 1, 0);
    },
    paddedFrame() {
      return String(this.currentFrame).padStart(this.result?.media?.framePad || 6, "0");
    },
    currentFrameSrc() {
      return this.buildFrameUrl(this.frameMode);
    },
    primaryCompareFrameSrc() {
      return this.buildFrameUrl("input");
    },
    secondaryCompareFrameSrc() {
      return this.buildFrameUrl(this.comparisonFrameKey);
    },
    currentTimeText() {
      if (!this.result) return "0.00s";
      const time = this.currentFrame / Math.max(this.result.metadata.fps, 1);
      return `${time.toFixed(2)}s`;
    },
    totalTimeText() {
      if (!this.result) return "0.00s";
      const total = this.maxFrameIndex / Math.max(this.result.metadata.fps, 1);
      return `${total.toFixed(2)}s`;
    },
    middleTimeText() {
      if (!this.result) return "0.00s";
      const middle = (this.maxFrameIndex * 0.5) / Math.max(this.result.metadata.fps, 1);
      return `${middle.toFixed(2)}s`;
    },
    chatSourceLabel() {
      if (this.lastChatSource === "openai") return "OpenAI Coach";
      if (this.lastChatSource === "kimi") return "Kimi Coach";
      if (this.lastChatError) return "Local Coach (fallback)";
      return "Local Coach";
    },
  },
  watch: {
    currentFrame(frameIndex) {
      const normalizedFrame = Math.max(0, Math.min(this.maxFrameIndex, Number(frameIndex) || 0));
      if (normalizedFrame !== frameIndex) {
        this.currentFrame = normalizedFrame;
        return;
      }
      const hit = this.segments.find((item) => item.startFrame <= normalizedFrame && item.endFrame >= normalizedFrame);
      if (hit && hit.id !== this.selectedSegmentId) {
        this.selectedSegmentId = hit.id;
      }
      if (normalizedFrame >= this.maxFrameIndex && this.comparePlaying) {
        this.stopComparePlayback();
      }
    },
    compareMode() {
      this.stopComparePlayback();
    },
  },
  methods: {
    handleFileChange(event) {
      const file = event.target.files?.[0];
      this.selectedFile = file || null;
      this.errorMessage = "";
    },
    formatFileSize(size) {
      if (!size && size !== 0) return "";
      const mb = size / (1024 * 1024);
      return `${mb.toFixed(1)} MB`;
    },
    resetTask() {
      this.stopComparePlayback();
      this.selectedFile = null;
      this.uploading = false;
      this.uploadProgress = 0;
      this.task = null;
      this.errorMessage = "";
      this.currentFrame = 0;
      this.frameMode = "corrected_overlay";
      this.compareMode = "corrected";
      this.comparePlaybackRate = 1;
      this.chatInput = "";
      this.chatMessages = [];
      this.selectedSegmentId = "";
      this.videoErrorMap = {};
      this.stopPolling();
    },
    submitAnalysis() {
      if (!this.selectedFile || this.uploading) return;
      const formData = new FormData();
      formData.append("video", this.selectedFile);
      this.uploading = true;
      this.uploadProgress = 0;
      this.errorMessage = "";
      this.videoErrorMap = {};
      this.stopComparePlayback();

      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/tasks");
      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable) {
          this.uploadProgress = Math.min(99, Math.round((event.loaded / event.total) * 100));
        }
      };
      xhr.onload = () => {
        this.uploading = false;
        if (xhr.status >= 200 && xhr.status < 300) {
          this.uploadProgress = 100;
          this.task = JSON.parse(xhr.responseText);
          this.startPolling();
        } else {
          const payload = JSON.parse(xhr.responseText || "{}");
          this.errorMessage = payload.error || "上传失败";
        }
      };
      xhr.onerror = () => {
        this.uploading = false;
        this.errorMessage = "网络错误，任务提交失败。";
      };
      xhr.send(formData);
    },
    startPolling() {
      this.stopPolling();
      this.fetchTask();
      this.pollHandle = window.setInterval(this.fetchTask, 1800);
    },
    stopPolling() {
      if (this.pollHandle) {
        window.clearInterval(this.pollHandle);
        this.pollHandle = null;
      }
    },
    async fetchTask() {
      if (!this.task?.id) return;
      const response = await fetch(`/api/tasks/${this.task.id}`);
      const payload = await response.json();
      this.task = payload;
      if (payload.status === "completed") {
        this.stopPolling();
        this.stopComparePlayback();
        this.currentFrame = 0;
        this.frameMode = "corrected_overlay";
        this.compareMode = "corrected";
        this.selectedSegmentId = this.selectedSegmentId || payload.result.analysis.segments?.[0]?.id || "";
        this.videoErrorMap = {};
        if (!this.chatMessages.length) {
          this.chatMessages.push({ role: "assistant", content: payload.result.analysis.overview.summary });
        }
      }
      if (payload.status === "failed") {
        this.stopPolling();
        this.stopComparePlayback();
        this.errorMessage = payload.error || "分析失败";
      }
    },
    jumpToFrame(frameIndex) {
      this.currentFrame = Math.max(0, Math.min(this.maxFrameIndex, Number(frameIndex) || 0));
    },
    selectSegment(segmentId) {
      this.selectedSegmentId = segmentId;
      const segment = this.segments.find((item) => item.id === segmentId);
      if (segment) {
        this.jumpToFrame(segment.keyFrames?.[1]?.frameIndex ?? segment.startFrame);
      }
    },
    segmentStyle(segment) {
      return {
        left: `${segment.left}%`,
        width: `${Math.max(segment.width, 4)}%`,
      };
    },
    keyFrameStyle(marker) {
      const ratio = this.maxFrameIndex <= 0 ? 0 : (marker.frameIndex / this.maxFrameIndex) * 100;
      return { left: `${Math.max(0, Math.min(100, ratio))}%` };
    },
    jumpToTimelinePosition(event) {
      const rect = event.currentTarget.getBoundingClientRect();
      const ratio = (event.clientX - rect.left) / rect.width;
      this.jumpToFrame(Math.round(this.maxFrameIndex * Math.max(0, Math.min(1, ratio))));
    },
    frameBase(kind) {
      if (!this.result?.media) return "";
      const frameSources = this.result.media.frameSources || {};
      if (frameSources[kind]) return frameSources[kind];
      const base = this.result.media.framesBase;
      return base ? `${base}/${kind}` : "";
    },
    buildFrameUrl(kind, frameIndex = this.currentFrame) {
      if (!this.result?.media) return "";
      const base = this.frameBase(kind);
      if (!base) {
        return this.result.media.previewImage || "";
      }
      const frameNumber = Math.max(0, Math.min(this.maxFrameIndex, Number(frameIndex) || 0));
      const filename = String(frameNumber).padStart(this.result.media.framePad || 6, "0");
      const frameExt = String(this.result.media.frameExt || "jpg").toLowerCase();
      return `${base}/${filename}.${frameExt === "png" ? "png" : "jpg"}`;
    },
    toggleComparePlayback() {
      if (this.comparePlaying) {
        this.stopComparePlayback();
      } else {
        this.startComparePlayback();
      }
    },
    startComparePlayback() {
      if (!this.hasResult || this.comparePlaying) return;
      if (this.currentFrame >= this.maxFrameIndex) {
        this.currentFrame = 0;
      }
      this.comparePlaying = true;
      this.compareLastTickAt = 0;
      this.queueCompareTick();
    },
    stopComparePlayback() {
      this.comparePlaying = false;
      this.compareLastTickAt = 0;
      if (this.compareAnimationHandle) {
        window.cancelAnimationFrame(this.compareAnimationHandle);
        this.compareAnimationHandle = null;
      }
    },
    queueCompareTick() {
      if (!this.comparePlaying) return;
      this.compareAnimationHandle = window.requestAnimationFrame((timestamp) => this.tickComparePlayback(timestamp));
    },
    tickComparePlayback(timestamp) {
      if (!this.comparePlaying || !this.hasResult) return;
      const fps = Math.max(Number(this.result?.metadata?.fps) || 1, 1);
      const frameDuration = 1000 / (fps * Math.max(this.comparePlaybackRate, 0.1));
      if (!this.compareLastTickAt) {
        this.compareLastTickAt = timestamp;
      }
      const elapsed = timestamp - this.compareLastTickAt;
      if (elapsed >= frameDuration) {
        const framesToAdvance = Math.max(1, Math.floor(elapsed / frameDuration));
        const nextFrame = this.currentFrame + framesToAdvance;
        if (nextFrame >= this.maxFrameIndex) {
          this.currentFrame = this.maxFrameIndex;
          this.stopComparePlayback();
          return;
        }
        this.currentFrame = nextFrame;
        this.compareLastTickAt = timestamp;
      }
      this.queueCompareTick();
    },
    stepCompareFrame(delta) {
      this.stopComparePlayback();
      this.jumpToFrame(this.currentFrame + delta);
    },
    setComparePlaybackRate(rate) {
      this.comparePlaybackRate = Number(rate) || 1;
      this.compareLastTickAt = 0;
    },
    handleVideoError(key) {
      this.videoErrorMap = {
        ...this.videoErrorMap,
        [key]: true,
      };
    },
    async sendChat() {
      if (!this.chatInput.trim() || this.chatSending || !this.task?.id) return;
      const question = this.chatInput.trim();
      this.chatMessages.push({ role: "user", content: question });
      this.chatInput = "";
      this.chatSending = true;
      try {
        const response = await fetch(`/api/tasks/${this.task.id}/chat`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question, segmentId: this.selectedSegmentId || null }),
        });
        const payload = await response.json();
        if (!response.ok) {
          throw new Error(payload.error || "问答失败");
        }
        this.lastChatSource = payload.message.source;
        this.lastChatError = payload.message.providerError || "";
        this.chatMessages.push({ role: "assistant", content: payload.message.answer });
      } catch (error) {
        this.chatMessages.push({ role: "assistant", content: `问答失败：${error.message}` });
      } finally {
        this.chatSending = false;
      }
    },
  },
  async mounted() {
    window.__app__ = this;
    const benchmarkTaskId = getBenchmarkTaskId();
    if (!benchmarkTaskId) {
      window.__benchmarkReadyAt = performance.now();
      window.__benchmarkReady = true;
      return;
    }
    try {
      const task = await fetchBenchmarkTask(benchmarkTaskId);
      this.task = task;
      this.errorMessage = "";
      this.currentFrame = 0;
      this.frameMode = "corrected_overlay";
      this.compareMode = "corrected";
      this.comparePlaybackRate = 1;
      this.selectedSegmentId = task.result?.analysis?.segments?.[0]?.id || "";
      this.videoErrorMap = {};
      this.chatMessages = task.result?.analysis?.overview?.summary
        ? [{ role: "assistant", content: task.result.analysis.overview.summary }]
        : [];
    } catch (error) {
      this.errorMessage = error.message;
    } finally {
      window.requestAnimationFrame(() => {
        window.__benchmarkReadyAt = performance.now();
        window.__benchmarkReady = true;
      });
    }
  },
  beforeUnmount() {
    this.stopPolling();
    this.stopComparePlayback();
    if (window.__app__ === this) {
      window.__app__ = null;
    }
  },
}).mount("#app");
