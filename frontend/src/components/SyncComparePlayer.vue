<template>
  <section class="panel sync-panel">
    <div class="panel-head">
      <div>
        <p class="card-kicker">Sync Compare</p>
        <h3>双视频同步回放</h3>
      </div>
      <span class="sync-status-pill" :class="{ locked: comparePlaying }">{{
        compareStatusText
      }}</span>
    </div>
    <div class="sync-toolbar">
      <div class="sync-mode-switch">
        <button
          v-for="mode in compareModes"
          :key="mode.key"
          :class="{ active: compareMode === mode.key }"
          @click="setCompareMode(mode.key)"
        >
          {{ mode.label }}
        </button>
      </div>
      <div class="sync-playback-controls">
        <div class="sync-transport">
          <button class="ghost-btn" @click="stepCompareFrame(-1)">
            上一帧
          </button>
          <button class="primary-btn" @click="toggleComparePlayback">
            {{ comparePlaying ? "暂停回放" : "开始回放" }}
          </button>
          <button class="ghost-btn" @click="stepCompareFrame(1)">下一帧</button>
        </div>
        <label class="sync-rate">
          <span>速率</span>
          <select
            v-model.number="comparePlaybackRate"
            @change="setComparePlaybackRate(comparePlaybackRate)"
          >
            <option
              v-for="rate in compareRateOptions"
              :key="rate"
              :value="rate"
            >
              {{ rate }}x
            </option>
          </select>
        </label>
      </div>
    </div>
    <p class="sync-caption">{{ comparisonCaption }}</p>
    <p v-if="compareMode === 'corrected'" class="coach-guided-note">
      建议性纠正轨迹（coach-guided）仅用于教练辅助对比，不代表真实人体重建。
    </p>
    <div class="sync-scrubber">
      <input
        v-model.number="localFrame"
        type="range"
        min="0"
        :max="maxFrameIndex"
      />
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
            fetchpriority="high"
          />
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
            fetchpriority="high"
          />
        </div>
      </article>
    </div>
  </section>
</template>

<script setup lang="ts">
import { computed, ref, watch } from "vue";

import { track } from "../lib/analytics";
import {
  FRAME_PRELOAD_RADIUS_IDLE,
  FRAME_PRELOAD_RADIUS_PLAYING,
  PLAYBACK_EMIT_INTERVAL,
  buildFrameUrl,
  clampFrameIndex,
  formatFrameTime,
} from "../lib/frame-utils";
import type { CompareMode, SelectOption, TaskResult } from "../types/analysis";

const props = defineProps<{
  result: TaskResult | null;
  frame: number;
  compareModes: SelectOption<CompareMode>[];
  compareRateOptions: number[];
}>();

const emit = defineEmits<{
  "frame-change": [frameIndex: number];
}>();

const localFrame = ref(0);
const compareMode = ref<CompareMode>("corrected");
const comparePlaying = ref(false);
const comparePlaybackRate = ref(1);
const compareAnimationHandle = ref<number | null>(null);
const compareLastTickAt = ref(0);
const pendingEmitHandle = ref<number | null>(null);
const preloadedFrameUrls = new Set<string>();

const maxFrameIndex = computed(() =>
  Math.max((props.result?.metadata?.frameCount || 1) - 1, 0),
);
const comparisonFrameKey = computed(() =>
  compareMode.value === "corrected" ? "corrected_overlay" : "overlay",
);
const comparisonVideoTitle = computed(() =>
  compareMode.value === "corrected" ? "纠正叠加帧" : "Overlay 叠加帧",
);
const comparisonCaption = computed(() =>
  compareMode.value === "corrected"
    ? "同步对比改为逐帧回放，播放期只刷新播放器本体，页面其余分析区域按较低频率同步。"
    : "原视频与骨架叠加结果按同一帧号联动，可直接观察识别结果与真实动作的对应关系。",
);
const compareStatusText = computed(() =>
  comparePlaying.value ? "逐帧播放中" : "逐帧已暂停",
);
const paddedFrame = computed(() =>
  String(localFrame.value).padStart(props.result?.media?.framePad || 6, "0"),
);
const primaryCompareFrameSrc = computed(() =>
  buildFrameUrl(props.result, "input", localFrame.value),
);
const secondaryCompareFrameSrc = computed(() =>
  buildFrameUrl(props.result, comparisonFrameKey.value, localFrame.value),
);
const currentTimeText = computed(() =>
  formatFrameTime(props.result, localFrame.value),
);
const totalTimeText = computed(() =>
  formatFrameTime(props.result, maxFrameIndex.value),
);
const syncTimeLabel = computed(
  () => `${currentTimeText.value} / ${totalTimeText.value}`,
);

function preloadImage(url: string) {
  if (!url || preloadedFrameUrls.has(url)) return;
  const image = new Image();
  image.decoding = "async";
  image.src = url;
  preloadedFrameUrls.add(url);
}

function preloadNearbyFrames(centerFrame: number) {
  if (!props.result) return;
  const radius = comparePlaying.value
    ? FRAME_PRELOAD_RADIUS_PLAYING
    : FRAME_PRELOAD_RADIUS_IDLE;
  const frames = new Set([clampFrameIndex(centerFrame, maxFrameIndex.value)]);
  for (let offset = 1; offset <= radius; offset += 1) {
    frames.add(clampFrameIndex(centerFrame + offset, maxFrameIndex.value));
    frames.add(clampFrameIndex(centerFrame - offset, maxFrameIndex.value));
  }
  frames.forEach((frameIndex) => {
    preloadImage(buildFrameUrl(props.result, "input", frameIndex));
    preloadImage(
      buildFrameUrl(props.result, comparisonFrameKey.value, frameIndex),
    );
  });
}

function emitFrameChange(immediate = false) {
  if (pendingEmitHandle.value !== null) {
    window.clearTimeout(pendingEmitHandle.value);
    pendingEmitHandle.value = null;
  }
  if (immediate) {
    emit("frame-change", localFrame.value);
    return;
  }
  pendingEmitHandle.value = window.setTimeout(() => {
    emit("frame-change", localFrame.value);
    pendingEmitHandle.value = null;
  }, PLAYBACK_EMIT_INTERVAL);
}

function queueCompareTick() {
  if (!comparePlaying.value) return;
  compareAnimationHandle.value = window.requestAnimationFrame((timestamp) =>
    tickComparePlayback(timestamp),
  );
}

function stopComparePlayback() {
  comparePlaying.value = false;
  compareLastTickAt.value = 0;
  if (compareAnimationHandle.value !== null) {
    window.cancelAnimationFrame(compareAnimationHandle.value);
    compareAnimationHandle.value = null;
  }
  if (pendingEmitHandle.value !== null) {
    window.clearTimeout(pendingEmitHandle.value);
    pendingEmitHandle.value = null;
  }
  emit("frame-change", localFrame.value);
}

function startComparePlayback() {
  if (!props.result || comparePlaying.value) return;
  if (localFrame.value >= maxFrameIndex.value) {
    localFrame.value = 0;
  }
  comparePlaying.value = true;
  compareLastTickAt.value = 0;
  preloadNearbyFrames(localFrame.value);
  queueCompareTick();
}

function toggleComparePlayback() {
  if (comparePlaying.value) {
    stopComparePlayback();
  } else {
    startComparePlayback();
  }
  track("compare_play_toggled", {
    compareMode: compareMode.value,
    playing: comparePlaying.value,
    playbackRate: comparePlaybackRate.value,
  });
}

function tickComparePlayback(timestamp: number) {
  if (!comparePlaying.value || !props.result) return;
  const fps = Math.max(Number(props.result?.metadata?.fps) || 1, 1);
  const frameDuration = 1000 / (fps * Math.max(comparePlaybackRate.value, 0.1));
  if (!compareLastTickAt.value) {
    compareLastTickAt.value = timestamp;
  }
  const elapsed = timestamp - compareLastTickAt.value;
  if (elapsed >= frameDuration) {
    const framesToAdvance = Math.max(1, Math.floor(elapsed / frameDuration));
    const nextFrame = localFrame.value + framesToAdvance;
    if (nextFrame >= maxFrameIndex.value) {
      localFrame.value = maxFrameIndex.value;
      stopComparePlayback();
      return;
    }
    localFrame.value = nextFrame;
    compareLastTickAt.value = timestamp;
  }
  queueCompareTick();
}

function stepCompareFrame(delta: number) {
  stopComparePlayback();
  localFrame.value = clampFrameIndex(
    localFrame.value + delta,
    maxFrameIndex.value,
  );
  track("compare_stepped", {
    delta,
    frameIndex: localFrame.value,
  });
}

function setComparePlaybackRate(rate: number) {
  comparePlaybackRate.value = Number(rate) || 1;
  compareLastTickAt.value = 0;
  track("compare_rate_changed", {
    playbackRate: comparePlaybackRate.value,
  });
}

function setCompareMode(mode: CompareMode) {
  if (compareMode.value === mode) return;
  compareMode.value = mode;
  track("compare_mode_changed", { compareMode: mode });
}

watch(
  () => props.result,
  () => {
    stopComparePlayback();
    localFrame.value = clampFrameIndex(props.frame, maxFrameIndex.value);
    preloadedFrameUrls.clear();
    preloadNearbyFrames(localFrame.value);
  },
  { immediate: true },
);

watch(
  () => props.frame,
  (nextFrame) => {
    if (comparePlaying.value) return;
    const normalizedFrame = clampFrameIndex(nextFrame, maxFrameIndex.value);
    if (normalizedFrame !== localFrame.value) {
      localFrame.value = normalizedFrame;
    }
  },
);

watch(compareMode, () => {
  stopComparePlayback();
  preloadNearbyFrames(localFrame.value);
});

watch(localFrame, (nextFrame) => {
  const normalizedFrame = clampFrameIndex(nextFrame, maxFrameIndex.value);
  if (normalizedFrame !== nextFrame) {
    localFrame.value = normalizedFrame;
    return;
  }
  preloadNearbyFrames(normalizedFrame);
  emitFrameChange(!comparePlaying.value);
  if (normalizedFrame >= maxFrameIndex.value && comparePlaying.value) {
    stopComparePlayback();
  }
});

defineExpose({
  toggleComparePlayback,
  comparePlaying,
});
</script>
