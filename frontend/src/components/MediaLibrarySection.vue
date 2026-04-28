<template>
  <section v-if="hasResult" class="panel section-panel deferred-section">
    <div class="panel-head">
      <div>
        <p class="card-kicker">Media Library</p>
        <h3>结果视频集合</h3>
      </div>
      <button
        class="ghost-btn section-toggle"
        @click="store.toggleSection('videos')"
      >
        {{ sectionExpanded.videos ? "收起" : "展开" }}
      </button>
    </div>
    <p class="section-note">
      默认不挂载视频播放器，避免任务完成后一次性拉起全部解码与元数据加载。
    </p>
    <div
      v-if="sectionMounted.videos"
      v-show="sectionExpanded.videos"
      class="section-body deferred-content"
    >
      <div class="videos-grid">
        <article
          v-for="video in videoCards"
          :key="video.key"
          class="panel media-panel"
        >
          <div class="panel-head compact">
            <div>
              <p class="card-kicker">{{ video.kicker }}</p>
              <h3>{{ video.title }}</h3>
            </div>
          </div>
          <video
            v-if="!videoErrorMap[video.key]"
            class="media-player"
            :src="video.src"
            controls
            preload="metadata"
            @error="store.handleVideoError(video.key)"
          ></video>
          <div v-else class="media-fallback">
            <p>
              当前浏览器无法直接解码这个视频，请优先使用上方逐帧同步播放器，或单独打开原文件查看。
            </p>
            <a
              class="media-link"
              :href="video.src"
              target="_blank"
              rel="noreferrer"
              >打开原文件</a
            >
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
const {
  hasResult,
  sectionExpanded,
  sectionMounted,
  videoCards,
  videoErrorMap,
} = storeToRefs(store);
</script>
