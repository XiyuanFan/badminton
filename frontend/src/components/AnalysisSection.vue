<template>
  <section v-if="hasResult" class="panel section-panel deferred-section">
    <div class="panel-head">
      <div>
        <p class="card-kicker">Analysis</p>
        <h3>动作偏差与风险说明</h3>
      </div>
      <button
        class="ghost-btn section-toggle"
        @click="store.toggleSection('analysis')"
      >
        {{ sectionExpanded.analysis ? "收起" : "展开" }}
      </button>
    </div>
    <p class="section-note">
      分析卡片默认延后挂载，先保住结果首屏与逐帧工作台的加载速度。
    </p>
    <div
      v-if="sectionMounted.analysis"
      v-show="sectionExpanded.analysis"
      class="section-body deferred-content"
    >
      <div class="analysis-grid">
        <article v-for="segment in segments" :key="segment.id" class="panel">
          <div class="panel-head compact">
            <div>
              <p class="card-kicker">{{ segment.label }}</p>
              <h3>{{ segment.startTime }}s - {{ segment.endTime }}s</h3>
            </div>
            <span class="status-pill completed">{{
              segment.confidenceText
            }}</span>
          </div>
          <div class="analysis-columns">
            <div>
              <h4>偏差点</h4>
              <ul class="issue-list">
                <li v-for="item in segment.deviations" :key="item.title">
                  <strong>{{ item.title }}</strong>
                  <span>{{ item.detail }}</span>
                </li>
              </ul>
            </div>
            <div>
              <h4>风险提示</h4>
              <ul class="issue-list compact-list">
                <li v-for="risk in segment.risks" :key="risk">{{ risk }}</li>
              </ul>
              <h4>纠正建议</h4>
              <ol class="tip-list">
                <li v-for="tip in segment.suggestions" :key="tip">{{ tip }}</li>
              </ol>
            </div>
          </div>
        </article>
      </div>
    </div>
  </section>
</template>

<script setup lang="ts">
import { storeToRefs } from "pinia";

import { useAnalysisStore } from "../stores/analysis";

const store = useAnalysisStore();
const { hasResult, sectionExpanded, sectionMounted, segments } =
  storeToRefs(store);
</script>
