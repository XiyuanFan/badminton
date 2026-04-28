<template>
  <section v-if="task" class="status-grid">
    <article class="panel stage-panel">
      <div class="panel-head">
        <div>
          <p class="card-kicker">处理流程</p>
          <h3>{{ stageTitle }}</h3>
        </div>
        <span class="status-pill" :class="task.status">{{
          stageStatusText
        }}</span>
      </div>
      <p class="stage-message">{{ task.message }}</p>
      <div class="bar-track large">
        <div
          class="bar-fill"
          :style="{ width: `${Math.round((task.progress || 0) * 100)}%` }"
        ></div>
      </div>
      <div class="stage-list">
        <div
          v-for="item in stageItems"
          :key="item.key"
          class="stage-item"
          :class="item.state"
        >
          <span>{{ item.label }}</span>
          <small>{{ item.stateText }}</small>
        </div>
      </div>
    </article>
    <article v-if="hasResult && result" class="panel summary-panel">
      <div class="panel-head">
        <div>
          <p class="card-kicker">分析概览</p>
          <h3>{{ result.analysis.overview.summary }}</h3>
        </div>
      </div>
      <div class="summary-badges">
        <span>{{ result.analysis.overview.dominantSide }}</span>
        <span>{{ result.analysis.overview.poseMode }}</span>
        <span>{{ result.metadata.frameCount }} 帧</span>
        <span>{{ result.metadata.fps }} FPS</span>
      </div>
      <div class="finding-list">
        <span
          v-for="finding in result.analysis.overview.topFindings"
          :key="finding"
          >{{ finding }}</span
        >
      </div>
    </article>
  </section>
</template>

<script setup lang="ts">
import { storeToRefs } from "pinia";

import { useAnalysisStore } from "../stores/analysis";

const store = useAnalysisStore();
const { hasResult, result, stageItems, stageStatusText, stageTitle, task } =
  storeToRefs(store);
</script>
