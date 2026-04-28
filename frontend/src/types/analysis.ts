export type TaskStatus = "queued" | "running" | "completed" | "failed";
export type FrameMode = "overlay" | "stick" | "corrected" | "corrected_overlay";
export type CompareMode = "overlay" | "corrected";
export type SectionKey = "videos" | "analysis" | "chat";
export type MetricStatus = "good" | "warning" | "neutral" | "error" | string;

export interface SelectOption<T extends string | number> {
  key: T;
  label: string;
}

export interface AnalysisMetric {
  label: string;
  value: string;
  status: MetricStatus;
}

export interface SegmentDeviation {
  title: string;
  detail: string;
  impact?: string;
  suggestion?: string;
}

export interface SegmentKeyFrame {
  label: string;
  frameIndex: number;
  note: string;
  imageUrl: string;
}

export interface AnalysisSegment {
  id: string;
  label: string;
  labelKey?: string;
  confidence?: number;
  confidenceText: string;
  score?: number;
  startFrame: number;
  endFrame: number;
  startTime: number;
  endTime: number;
  metrics: AnalysisMetric[];
  deviations: SegmentDeviation[];
  risks: string[];
  suggestions: string[];
  keyFrames: SegmentKeyFrame[];
  [key: string]: unknown;
}

export interface AnalysisOverview {
  dominantSide: string;
  summary: string;
  topFindings: string[];
  poseMode: string;
  [key: string]: unknown;
}

export interface TaskMetadata {
  fps: number;
  frameCount: number;
  width: number;
  height: number;
  poseSource?: string;
  usedFallbackPose?: boolean;
  poseError?: string | null;
  [key: string]: unknown;
}

export interface TaskMedia {
  inputVideo?: string;
  overlayVideo?: string;
  stickVideo?: string;
  correctedStickVideo?: string;
  correctedOverlayVideo?: string;
  correctedVideo?: string;
  previewImage?: string;
  framesBase?: string;
  frameSources?: Record<string, string>;
  framePad?: number;
  frameExt?: string;
  [key: string]: unknown;
}

export interface TaskResult {
  taskId?: string;
  metadata: TaskMetadata;
  analysis: {
    overview: AnalysisOverview;
    segments: AnalysisSegment[];
    [key: string]: unknown;
  };
  media: TaskMedia;
  [key: string]: unknown;
}

export interface ChatHistoryMessage {
  role: "user" | "assistant";
  content: string;
}

export interface TaskPayload {
  id: string;
  filename: string;
  status: TaskStatus | string;
  stage: string;
  progress: number;
  message: string;
  error: string | null;
  debug: string | null;
  result: TaskResult | null;
  chatHistory: ChatHistoryMessage[];
  createdAt: string;
  updatedAt: string;
}

export interface ChatApiPayload {
  message: {
    answer: string;
    source: string;
    providerError?: string | null;
    skill?: string;
    toolWhitelist?: string[];
    structured?: {
      skill: string;
      summary: string;
      keyPoints: string[];
      actions: string[];
      evidence: string[];
      caution: string;
      confidence: string;
    };
    [key: string]: unknown;
  };
  chatHistory: ChatHistoryMessage[];
}

export interface StageItem {
  key: string;
  label: string;
  state: "idle" | "active" | "done" | "error";
  stateText: string;
}

export interface TimelineSegment extends AnalysisSegment {
  left: number;
  width: number;
}

export interface TimelineMarker {
  id: string;
  segmentId: string;
  segmentLabel: string;
  frameIndex: number;
  label: string;
}

export interface VideoCard {
  key: string;
  kicker: string;
  title: string;
  src: string;
}

export interface TelemetryEvent {
  name: string;
  at: string;
  path: string;
  sessionId: string;
  payload?: Record<string, unknown>;
}

export interface BenchmarkBridge {
  currentFrame: number;
  selectedSegmentId: string;
  comparePlaying: boolean;
  toggleComparePlayback: () => void;
  jumpToFrame: (frameIndex: number) => void;
}

declare global {
  interface Window {
    __app__?: BenchmarkBridge | null;
    __benchmarkReady?: boolean;
    __benchmarkReadyAt?: number;
  }
}
