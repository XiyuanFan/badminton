const { createApp } = Vue;

const PLAYBACK_EMIT_INTERVAL = 120;
const FRAME_PRELOAD_RADIUS_IDLE = 2;
const FRAME_PRELOAD_RADIUS_PLAYING = 6;

function clampFrameIndex(frameIndex, maxFrameIndex) {
  const safeMax = Math.max(Number(maxFrameIndex) || 0, 0);
  return Math.max(0, Math.min(safeMax, Number(frameIndex) || 0));
}

function frameBaseForResult(result, kind) {
  if (!result?.media) return "";
  const frameSources = result.media.frameSources || {};
  if (frameSources[kind]) return frameSources[kind];
  const base = result.media.framesBase;
  return base ? `${base}/${kind}` : "";
}

function buildFrameUrl(result, kind, frameIndex = 0) {
  if (!result?.media) return "";
  const base = frameBaseForResult(result, kind);
  if (!base) {
    return result.media.previewImage || "";
  }
  const maxFrameIndex = Math.max((result.metadata?.frameCount || 1) - 1, 0);
  const frameNumber = clampFrameIndex(frameIndex, maxFrameIndex);
  const filename = String(frameNumber).padStart(result.media.framePad || 6, "0");
  const frameExt = String(result.media.frameExt || "jpg").toLowerCase();
  return `${base}/${filename}.${frameExt === "png" ? "png" : "jpg"}`;
}

function formatFrameTime(result, frameIndex) {
  if (!result?.metadata) return "0.00s";
  const fps = Math.max(Number(result.metadata.fps) || 1, 1);
  return `${(clampFrameIndex(frameIndex, Math.max((result.metadata.frameCount || 1) - 1, 0)) / fps).toFixed(2)}s`;
}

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

const SyncComparePlayer = {
  props: {
    result: {
      type: Object,
      default: null,
    },
    frame: {
      type: Number,
      default: 0,
    },
    compareModes: {
      type: Array,
      default: () => [],
    },
    compareRateOptions: {
      type: Array,
      default: () => [],
    },
  },
  emits: ["frame-change"],
  data() {
    return {
      localFrame: 0,
      compareMode: "corrected",
      comparePlaying: false,
      comparePlaybackRate: 1,
      compareAnimationHandle: null,
      compareLastTickAt: 0,
      pendingEmitHandle: null,
      preloadedFrameUrls: new Set(),
    };
  },
  computed: {
    maxFrameIndex() {
      return Math.max((this.result?.metadata?.frameCount || 1) - 1, 0);
    },
    comparisonFrameKey() {
      return this.compareMode === "corrected" ? "corrected_overlay" : "overlay";
    },
    comparisonVideoTitle() {
      return this.compareMode === "corrected" ? "纠正叠加帧" : "Overlay 叠加帧";
    },
    comparisonCaption() {
      return this.compareMode === "corrected"
        ? "同步对比改为逐帧回放，播放期只刷新播放器本体，页面其余分析区域按较低频率同步。"
        : "原视频与骨架叠加结果按同一帧号联动，可直接观察识别结果与真实动作的对应关系。";
    },
    compareStatusText() {
      return this.comparePlaying ? "逐帧播放中" : "逐帧已暂停";
    },
    paddedFrame() {
      return String(this.localFrame).padStart(this.result?.media?.framePad || 6, "0");
    },
    primaryCompareFrameSrc() {
      return buildFrameUrl(this.result, "input", this.localFrame);
    },
    secondaryCompareFrameSrc() {
      return buildFrameUrl(this.result, this.comparisonFrameKey, this.localFrame);
    },
    currentTimeText() {
      return formatFrameTime(this.result, this.localFrame);
    },
    totalTimeText() {
      return formatFrameTime(this.result, this.maxFrameIndex);
    },
    syncTimeLabel() {
      return `${this.currentTimeText} / ${this.totalTimeText}`;
    },
  },
  watch: {
    result: {
      immediate: true,
      handler() {
        this.stopComparePlayback();
        this.localFrame = clampFrameIndex(this.frame, this.maxFrameIndex);
        this.preloadedFrameUrls.clear();
        this.preloadNearbyFrames(this.localFrame);
      },
    },
    frame(nextFrame) {
      if (this.comparePlaying) return;
      const normalizedFrame = clampFrameIndex(nextFrame, this.maxFrameIndex);
      if (normalizedFrame !== this.localFrame) {
        this.localFrame = normalizedFrame;
      }
    },
    compareMode() {
      this.stopComparePlayback();
      this.preloadNearbyFrames(this.localFrame);
    },
    localFrame(nextFrame) {
      const normalizedFrame = clampFrameIndex(nextFrame, this.maxFrameIndex);
      if (normalizedFrame !== nextFrame) {
        this.localFrame = normalizedFrame;
        return;
      }
      this.preloadNearbyFrames(normalizedFrame);
      this.emitFrameChange(!this.comparePlaying);
      if (normalizedFrame >= this.maxFrameIndex && this.comparePlaying) {
        this.stopComparePlayback();
      }
    },
  },
  methods: {
    jumpToFrame(frameIndex) {
      this.localFrame = clampFrameIndex(frameIndex, this.maxFrameIndex);
    },
    emitFrameChange(immediate = false) {
      if (this.pendingEmitHandle) {
        window.clearTimeout(this.pendingEmitHandle);
        this.pendingEmitHandle = null;
      }
      if (immediate) {
        this.$emit("frame-change", this.localFrame);
        return;
      }
      this.pendingEmitHandle = window.setTimeout(() => {
        this.$emit("frame-change", this.localFrame);
        this.pendingEmitHandle = null;
      }, PLAYBACK_EMIT_INTERVAL);
    },
    preloadImage(url) {
      if (!url || this.preloadedFrameUrls.has(url)) return;
      const image = new Image();
      image.decoding = "async";
      image.src = url;
      this.preloadedFrameUrls.add(url);
    },
    preloadNearbyFrames(centerFrame) {
      if (!this.result) return;
      const radius = this.comparePlaying ? FRAME_PRELOAD_RADIUS_PLAYING : FRAME_PRELOAD_RADIUS_IDLE;
      const frames = new Set([clampFrameIndex(centerFrame, this.maxFrameIndex)]);
      for (let offset = 1; offset <= radius; offset += 1) {
        frames.add(clampFrameIndex(centerFrame + offset, this.maxFrameIndex));
        frames.add(clampFrameIndex(centerFrame - offset, this.maxFrameIndex));
      }
      frames.forEach((frameIndex) => {
        this.preloadImage(buildFrameUrl(this.result, "input", frameIndex));
        this.preloadImage(buildFrameUrl(this.result, this.comparisonFrameKey, frameIndex));
      });
    },
    toggleComparePlayback() {
      if (this.comparePlaying) {
        this.stopComparePlayback();
      } else {
        this.startComparePlayback();
      }
    },
    startComparePlayback() {
      if (!this.result || this.comparePlaying) return;
      if (this.localFrame >= this.maxFrameIndex) {
        this.localFrame = 0;
      }
      this.comparePlaying = true;
      this.compareLastTickAt = 0;
      this.preloadNearbyFrames(this.localFrame);
      this.queueCompareTick();
    },
    stopComparePlayback() {
      this.comparePlaying = false;
      this.compareLastTickAt = 0;
      if (this.compareAnimationHandle) {
        window.cancelAnimationFrame(this.compareAnimationHandle);
        this.compareAnimationHandle = null;
      }
      if (this.pendingEmitHandle) {
        window.clearTimeout(this.pendingEmitHandle);
        this.pendingEmitHandle = null;
      }
      this.$emit("frame-change", this.localFrame);
    },
    queueCompareTick() {
      if (!this.comparePlaying) return;
      this.compareAnimationHandle = window.requestAnimationFrame((timestamp) => this.tickComparePlayback(timestamp));
    },
    tickComparePlayback(timestamp) {
      if (!this.comparePlaying || !this.result) return;
      const fps = Math.max(Number(this.result?.metadata?.fps) || 1, 1);
      const frameDuration = 1000 / (fps * Math.max(this.comparePlaybackRate, 0.1));
      if (!this.compareLastTickAt) {
        this.compareLastTickAt = timestamp;
      }
      const elapsed = timestamp - this.compareLastTickAt;
      if (elapsed >= frameDuration) {
        const framesToAdvance = Math.max(1, Math.floor(elapsed / frameDuration));
        const nextFrame = this.localFrame + framesToAdvance;
        if (nextFrame >= this.maxFrameIndex) {
          this.localFrame = this.maxFrameIndex;
          this.stopComparePlayback();
          return;
        }
        this.localFrame = nextFrame;
        this.compareLastTickAt = timestamp;
      }
      this.queueCompareTick();
    },
    stepCompareFrame(delta) {
      this.stopComparePlayback();
      this.jumpToFrame(this.localFrame + delta);
    },
    setComparePlaybackRate(rate) {
      this.comparePlaybackRate = Number(rate) || 1;
      this.compareLastTickAt = 0;
    },
  },
  beforeUnmount() {
    this.stopComparePlayback();
  },
  template: `
    <section class="panel sync-panel">
      <div class="panel-head">
        <div>
          <p class="card-kicker">Sync Compare</p>
          <h3>双视频同步播放</h3>
        </div>
        <span class="sync-status-pill" :class="{locked: comparePlaying}">{{ compareStatusText }}</span>
      </div>
      <div class="sync-toolbar">
        <div class="sync-mode-switch">
          <button
            v-for="mode in compareModes"
            :key="mode.key"
            @click="compareMode = mode.key"
            :class="{active: compareMode === mode.key}">
            {{ mode.label }}
          </button>
        </div>
        <div class="sync-playback-controls">
          <div class="sync-transport">
            <button class="ghost-btn" @click="stepCompareFrame(-1)">上一帧</button>
            <button class="primary-btn" @click="toggleComparePlayback">{{ comparePlaying ? '暂停回放' : '开始回放' }}</button>
            <button class="ghost-btn" @click="stepCompareFrame(1)">下一帧</button>
          </div>
          <label class="sync-rate">
            <span>速率</span>
            <select v-model.number="comparePlaybackRate" @change="setComparePlaybackRate(comparePlaybackRate)">
              <option v-for="rate in compareRateOptions" :key="rate" :value="rate">{{ rate }}x</option>
            </select>
          </label>
        </div>
      </div>
      <p class="sync-caption">{{ comparisonCaption }}</p>
      <p class="coach-guided-note" v-if="compareMode === 'corrected'">
        建议性纠正轨迹（coach-guided），仅用于教练辅助对比，不代表真实人体重建。
      </p>
      <div class="sync-scrubber">
        <input type="range" min="0" :max="maxFrameIndex" v-model.number="localFrame" />
        <div class="slider-meta">
          <span>Frame {{ paddedFrame }}</span>
          <span>{{ syncTimeLabel }}</span>
        </div>
      </div>
      <div class="sync-grid">
        <article class="sync-video-card">
          <div class="sync-video-head">
            <div>
              <p class="card-kicker">Primary</p>
              <h4>原视频逐帧</h4>
            </div>
            <span>{{ currentTimeText }}</span>
          </div>
          <div class="sync-frame-wrap">
            <img
              class="sync-frame"
              :src="primaryCompareFrameSrc"
              alt="原视频逐帧画面"
              loading="eager"
              decoding="async"
              fetchpriority="high" />
          </div>
        </article>
        <article class="sync-video-card">
          <div class="sync-video-head">
            <div>
              <p class="card-kicker">Secondary</p>
              <h4>{{ comparisonVideoTitle }}</h4>
            </div>
            <span v-if="compareMode === 'corrected'">coach-guided</span>
          </div>
          <div class="sync-frame-wrap">
            <img
              class="sync-frame"
              :src="secondaryCompareFrameSrc"
              :alt="comparisonVideoTitle"
              loading="eager"
              decoding="async"
              fetchpriority="high" />
          </div>
        </article>
      </div>
    </section>
  `,
};

createApp({
  components: {
    SyncComparePlayer,
  },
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
      chatInput: "",
      chatMessages: [],
      chatSending: false,
      selectedSegmentId: "",
      lastChatSource: "local",
      lastChatError: "",
      videoErrorMap: {},
      framePreloadCache: new Set(),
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
      compareRateOptions: [0.5, 1, 1.5, 2],
      sectionExpanded: {
        videos: false,
        analysis: false,
        chat: false,
      },
      sectionMounted: {
        videos: false,
        analysis: false,
        chat: false,
      },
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
    currentTimeText() {
      return formatFrameTime(this.result, this.currentFrame);
    },
    totalTimeText() {
      return formatFrameTime(this.result, this.maxFrameIndex);
    },
    middleTimeText() {
      return formatFrameTime(this.result, Math.round(this.maxFrameIndex * 0.5));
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
      const normalizedFrame = clampFrameIndex(frameIndex, this.maxFrameIndex);
      if (normalizedFrame !== frameIndex) {
        this.currentFrame = normalizedFrame;
        return;
      }
      const hit = this.segments.find((item) => item.startFrame <= normalizedFrame && item.endFrame >= normalizedFrame);
      if (hit && hit.id !== this.selectedSegmentId) {
        this.selectedSegmentId = hit.id;
      }
      this.preloadStudioFrames(normalizedFrame);
    },
    frameMode() {
      this.preloadStudioFrames(this.currentFrame);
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
    toggleSection(sectionKey) {
      this.sectionExpanded[sectionKey] = !this.sectionExpanded[sectionKey];
      if (this.sectionExpanded[sectionKey]) {
        this.sectionMounted[sectionKey] = true;
      }
    },
    resetTask() {
      this.selectedFile = null;
      this.uploading = false;
      this.uploadProgress = 0;
      this.task = null;
      this.errorMessage = "";
      this.currentFrame = 0;
      this.frameMode = "corrected_overlay";
      this.chatInput = "";
      this.chatMessages = [];
      this.selectedSegmentId = "";
      this.videoErrorMap = {};
      this.lastChatSource = "local";
      this.lastChatError = "";
      this.framePreloadCache.clear();
      this.sectionExpanded.videos = false;
      this.sectionExpanded.analysis = false;
      this.sectionExpanded.chat = false;
      this.sectionMounted.videos = false;
      this.sectionMounted.analysis = false;
      this.sectionMounted.chat = false;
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
      this.framePreloadCache.clear();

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
        this.currentFrame = 0;
        this.frameMode = "corrected_overlay";
        this.selectedSegmentId = this.selectedSegmentId || payload.result.analysis.segments?.[0]?.id || "";
        this.videoErrorMap = {};
        this.preloadStudioFrames(0);
        if (!this.chatMessages.length) {
          this.chatMessages.push({ role: "assistant", content: payload.result.analysis.overview.summary });
        }
      }
      if (payload.status === "failed") {
        this.stopPolling();
        this.errorMessage = payload.error || "分析失败";
      }
    },
    handleSyncFrameChange(frameIndex) {
      this.currentFrame = clampFrameIndex(frameIndex, this.maxFrameIndex);
    },
    jumpToFrame(frameIndex) {
      this.currentFrame = clampFrameIndex(frameIndex, this.maxFrameIndex);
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
    buildFrameUrl(kind, frameIndex = this.currentFrame) {
      return buildFrameUrl(this.result, kind, frameIndex);
    },
    preloadImage(url) {
      if (!url || this.framePreloadCache.has(url)) return;
      const image = new Image();
      image.decoding = "async";
      image.src = url;
      this.framePreloadCache.add(url);
    },
    preloadStudioFrames(centerFrame) {
      if (!this.result) return;
      const frames = new Set([clampFrameIndex(centerFrame, this.maxFrameIndex)]);
      for (let offset = 1; offset <= FRAME_PRELOAD_RADIUS_IDLE; offset += 1) {
        frames.add(clampFrameIndex(centerFrame + offset, this.maxFrameIndex));
        frames.add(clampFrameIndex(centerFrame - offset, this.maxFrameIndex));
      }
      frames.forEach((frameIndex) => {
        this.preloadImage(this.buildFrameUrl(this.frameMode, frameIndex));
      });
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
      this.selectedSegmentId = task.result?.analysis?.segments?.[0]?.id || "";
      this.videoErrorMap = {};
      this.preloadStudioFrames(0);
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
    if (window.__app__ === this) {
      window.__app__ = null;
    }
  },
}).mount("#app");
