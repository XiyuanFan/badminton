<template>
  <section v-if="hasResult" class="panel section-panel deferred-section">
    <div class="panel-head">
      <div>
        <p class="card-kicker">Coach Chat</p>
        <h3>围绕本次分析结果继续追问</h3>
      </div>
      <button
        class="ghost-btn section-toggle"
        @click="store.toggleSection('chat')"
      >
        {{ sectionExpanded.chat ? "收起" : "展开" }}
      </button>
    </div>
    <p class="section-note">
      聊天区也改成按需挂载，避免在结果页首屏同时初始化消息区和输入控件。
    </p>
    <div
      v-if="sectionMounted.chat"
      v-show="sectionExpanded.chat"
      class="section-body deferred-content"
    >
      <section class="chat-layout panel">
        <div class="panel-head">
          <div>
            <p class="card-kicker">Coach Chat</p>
            <h3>围绕本次分析结果继续追问</h3>
          </div>
          <span class="chat-source">{{ chatSourceLabel }}</span>
        </div>
        <p v-if="lastChatError" class="coach-guided-note">
          AI coach unavailable, using local fallback: {{ lastChatError }}
        </p>
        <div class="chat-window">
          <article
            v-for="(message, index) in chatMessages"
            :key="index"
            class="chat-message"
            :class="message.role"
          >
            <strong>{{ message.role === "user" ? "你" : "教练" }}</strong>
            <p>{{ message.content }}</p>
          </article>
        </div>
        <div class="chat-controls">
          <select v-model="selectedSegmentId">
            <option
              v-for="segment in segments"
              :key="segment.id"
              :value="segment.id"
            >
              {{ segment.label }} · {{ segment.startTime }}s
            </option>
          </select>
          <textarea
            v-model="chatInput"
            rows="3"
            placeholder="例如：为什么判定是杀球？我应该怎么改步伐？"
          ></textarea>
          <div class="actions-row end">
            <button
              class="primary-btn"
              :disabled="chatSending || !chatInput.trim()"
              @click="store.sendChat"
            >
              发送问题
            </button>
          </div>
        </div>
      </section>
    </div>
  </section>
</template>

<script setup lang="ts">
import { storeToRefs } from "pinia";

import { useAnalysisStore } from "../stores/analysis";

const store = useAnalysisStore();
const {
  chatInput,
  chatMessages,
  chatSending,
  chatSourceLabel,
  hasResult,
  lastChatError,
  sectionExpanded,
  sectionMounted,
  segments,
  selectedSegmentId,
} = storeToRefs(store);
</script>
