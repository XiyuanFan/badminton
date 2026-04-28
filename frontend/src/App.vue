<template>
  <div>
    <div class="ambient ambient-a"></div>
    <div class="ambient ambient-b"></div>
    <header class="hero shell">
      <div class="hero-copy panel">
        <p class="eyebrow">Badminton Intelligence Platform</p>
        <h1>上传训练视频，自动生成姿态、动作诊断与纠正建议。</h1>
        <p class="hero-text">
          平台会串起视频标准化、姿态估计、MotionAGFormer 3D
          重建、羽毛球动作识别、规则纠正骨架和教练问答，输出可直接复盘的训练结果。
        </p>
        <div class="hero-tags">
          <span>MotionAGFormer</span>
          <span>逐帧查看</span>
          <span>动作模板偏差</span>
          <span>教练问答</span>
        </div>
      </div>
      <section class="upload-card panel">
        <div class="upload-head">
          <p class="card-kicker">任务入口</p>
          <h2>提交分析</h2>
        </div>
        <label class="dropzone" :class="{ filled: selectedFile }">
          <input type="file" accept=".mp4,.mov,.m4v" @change="onFileChange" />
          <span class="dropzone-title">{{
            selectedFile ? selectedFile.name : "选择本地训练视频"
          }}</span>
          <span class="dropzone-subtitle"
            >支持 mp4 / mov，建议包含完整准备、击球、还原三段。</span
          >
        </label>
        <div v-if="selectedFile" class="upload-meta">
          <span>{{ store.formatFileSize(selectedFile.size) }}</span>
          <span>{{ selectedFile.type || "video/*" }}</span>
        </div>
        <div v-if="uploading" class="upload-progress">
          <div class="bar-track">
            <div
              class="bar-fill"
              :style="{ width: `${uploadProgress}%` }"
            ></div>
          </div>
          <span>上传进度 {{ uploadProgress }}%</span>
        </div>
        <div class="actions-row">
          <button
            class="primary-btn"
            :disabled="!selectedFile || uploading || taskRunning"
            @click="store.submitAnalysis"
          >
            提交分析
          </button>
          <button
            class="ghost-btn"
            :disabled="uploading"
            @click="store.resetTask"
          >
            重置
          </button>
        </div>
        <p v-if="errorMessage" class="inline-error">{{ errorMessage }}</p>
      </section>
    </header>

    <main class="shell stack">
      <StatusOverview />
      <SyncComparePlayer
        v-if="hasResult"
        ref="syncPlayerRef"
        :result="result"
        :frame="currentFrame"
        :compare-modes="compareModes"
        :compare-rate-options="compareRateOptions"
        @frame-change="handleSyncFrameChange"
      />
      <MediaLibrarySection />
      <FrameStudioSection />
      <AnalysisSection />
      <CoachChatSection />
    </main>
  </div>
</template>

<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref } from "vue";
import { storeToRefs } from "pinia";

import AnalysisSection from "./components/AnalysisSection.vue";
import CoachChatSection from "./components/CoachChatSection.vue";
import FrameStudioSection from "./components/FrameStudioSection.vue";
import MediaLibrarySection from "./components/MediaLibrarySection.vue";
import StatusOverview from "./components/StatusOverview.vue";
import SyncComparePlayer from "./components/SyncComparePlayer.vue";
import { useAnalysisStore } from "./stores/analysis";
import type { BenchmarkBridge } from "./types/analysis";

const store = useAnalysisStore();
const {
  compareModes,
  compareRateOptions,
  currentFrame,
  errorMessage,
  hasResult,
  result,
  selectedFile,
  taskRunning,
  uploading,
  uploadProgress,
  selectedSegmentId,
} = storeToRefs(store);

const syncPlayerRef = ref<{
  toggleComparePlayback: () => void;
  comparePlaying: boolean;
} | null>(null);
let benchmarkBridge: BenchmarkBridge | null = null;

const onFileChange = (event: Event) => {
  const target = event.target as HTMLInputElement | null;
  store.handleFileChange(target?.files?.[0] || null);
};

const handleSyncFrameChange = (frameIndex: number) => {
  store.jumpToFrame(frameIndex, "compare_player");
};

onMounted(async () => {
  benchmarkBridge = {
    get currentFrame() {
      return currentFrame.value;
    },
    get selectedSegmentId() {
      return selectedSegmentId.value;
    },
    get comparePlaying() {
      return syncPlayerRef.value?.comparePlaying ?? false;
    },
    toggleComparePlayback() {
      syncPlayerRef.value?.toggleComparePlayback();
    },
    jumpToFrame(frameIndex: number) {
      store.jumpToFrame(frameIndex, "benchmark");
    },
  };

  window.__app__ = benchmarkBridge;
  await store.initializeApp();
});

onBeforeUnmount(() => {
  store.stopPolling();
  if (window.__app__ === benchmarkBridge) {
    window.__app__ = null;
  }
});
</script>
