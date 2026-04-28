<template>
  <section v-if="hasResult" class="frame-layout deferred-section">
    <article class="panel frame-panel">
      <div class="panel-head">
        <div>
          <p class="card-kicker">Frame Studio</p>
          <h3>逐帧查看与关键帧标注</h3>
        </div>
        <div class="mode-switch">
          <button
            v-for="mode in frameModes"
            :key="mode.key"
            :class="{ active: frameMode === mode.key }"
            @click="store.setFrameMode(mode.key)"
          >
            {{ mode.label }}
          </button>
        </div>
      </div>
      <div class="frame-canvas-wrap">
        <img
          class="frame-canvas"
          :src="currentFrameSrc"
          alt="frame"
          loading="eager"
          decoding="async"
          fetchpriority="high"
        />
      </div>
      <div class="slider-wrap">
        <input
          v-model.number="currentFrame"
          type="range"
          min="0"
          :max="maxFrameIndex"
        />
        <div class="slider-meta">
          <span>Frame {{ paddedFrame }}</span>
          <span>{{ currentTimeText }}</span>
        </div>
      </div>
      <div class="timeline-panel">
        <div class="timeline-head">
          <div>
            <p class="card-kicker">Segment Timeline</p>
            <h4>多片段时间轴</h4>
          </div>
          <span class="timeline-current">
            {{
              currentSegment
                ? `${currentSegment.label} · ${currentSegment.startTime}s - ${currentSegment.endTime}s`
                : "当前帧未命中动作片段"
            }}
          </span>
        </div>
        <div class="timeline-track" @click="jumpToTimelinePosition">
          <div class="timeline-base"></div>
          <div
            v-for="segment in timelineSegments"
            :key="segment.id"
            class="timeline-segment"
            :class="{
              active: selectedSegmentId === segment.id,
              current: currentSegment && currentSegment.id === segment.id,
            }"
            :style="segmentStyle(segment)"
            @click.stop="store.selectSegment(segment.id, 'timeline')"
          >
            <span>{{ segment.label }}</span>
          </div>
          <button
            v-for="marker in timelineMarkers"
            :key="marker.id"
            type="button"
            class="timeline-keyframe"
            :style="keyFrameStyle(marker.frameIndex)"
            :title="`${marker.segmentLabel} · ${marker.label} · F${marker.frameIndex}`"
            @click.stop="store.jumpToFrame(marker.frameIndex, 'keyframe')"
          ></button>
          <div class="timeline-playhead" :style="playheadStyle"></div>
        </div>
        <div class="timeline-scale">
          <span>0s</span>
          <span>{{ middleTimeText }}</span>
          <span>{{ totalTimeText }}</span>
        </div>
        <div class="timeline-list">
          <button
            v-for="segment in timelineSegments"
            :key="`${segment.id}-list`"
            type="button"
            class="timeline-list-item"
            :class="{ active: selectedSegmentId === segment.id }"
            @click="store.selectSegment(segment.id, 'timeline_list')"
          >
            <strong>{{ segment.label }}</strong>
            <span>{{ segment.startTime }}s - {{ segment.endTime }}s</span>
            <small>{{ segment.confidenceText }}</small>
          </button>
        </div>
      </div>
    </article>
    <aside class="panel keyframe-panel">
      <div class="panel-head compact">
        <div>
          <p class="card-kicker">关键片段</p>
          <h3>动作标签与偏差</h3>
        </div>
      </div>
      <div class="segment-tabs">
        <button
          v-for="segment in segments"
          :key="segment.id"
          :class="{ active: selectedSegmentId === segment.id }"
          @click="store.selectSegment(segment.id, 'segment_tab')"
        >
          {{ segment.label }}
        </button>
      </div>
      <div v-if="selectedSegment" class="segment-card">
        <div class="segment-meta">
          <strong>{{ selectedSegment.label }}</strong>
          <span>{{ selectedSegment.confidenceText }}</span>
        </div>
        <p class="segment-range">
          {{ selectedSegment.startTime }}s - {{ selectedSegment.endTime }}s
        </p>
        <div class="metric-grid">
          <div
            v-for="metric in selectedSegment.metrics"
            :key="metric.label"
            class="metric-chip"
            :class="metric.status"
          >
            <span>{{ metric.label }}</span>
            <strong>{{ metric.value }}</strong>
          </div>
        </div>
        <div class="keyframe-list">
          <button
            v-for="frame in selectedSegment.keyFrames"
            :key="frame.label"
            class="keyframe-item"
            @click="store.jumpToFrame(frame.frameIndex, 'segment_keyframe')"
          >
            <img
              :src="frame.imageUrl"
              alt="key frame"
              loading="lazy"
              decoding="async"
            />
            <div>
              <strong>{{ frame.label }}</strong>
              <p>F{{ frame.frameIndex }} · {{ frame.note }}</p>
            </div>
          </button>
        </div>
      </div>
    </aside>
  </section>
</template>

<script setup lang="ts">
import { storeToRefs } from "pinia";

import { useAnalysisStore } from "../stores/analysis";
import type { TimelineSegment } from "../types/analysis";

const store = useAnalysisStore();
const {
  currentFrame,
  currentFrameSrc,
  currentSegment,
  currentTimeText,
  frameMode,
  frameModes,
  hasResult,
  maxFrameIndex,
  middleTimeText,
  paddedFrame,
  playheadStyle,
  selectedSegment,
  selectedSegmentId,
  segments,
  timelineMarkers,
  timelineSegments,
  totalTimeText,
} = storeToRefs(store);

const segmentStyle = (segment: TimelineSegment) => ({
  left: `${segment.left}%`,
  width: `${Math.max(segment.width, 4)}%`,
});

const keyFrameStyle = (frameIndex: number) => {
  const ratio =
    maxFrameIndex.value <= 0 ? 0 : (frameIndex / maxFrameIndex.value) * 100;
  return { left: `${Math.max(0, Math.min(100, ratio))}%` };
};

const jumpToTimelinePosition = (event: MouseEvent) => {
  const target = event.currentTarget as HTMLElement | null;
  if (!target) return;
  const rect = target.getBoundingClientRect();
  const ratio = (event.clientX - rect.left) / rect.width;
  store.jumpToFrame(
    Math.round(maxFrameIndex.value * Math.max(0, Math.min(1, ratio))),
    "timeline_track",
  );
};
</script>
