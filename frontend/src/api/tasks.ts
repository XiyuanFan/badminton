import type { ChatApiPayload, TaskPayload } from "../types/analysis";

async function parseJson<T>(response: Response): Promise<T> {
  const payload = (await response.json()) as T;
  return payload;
}

export async function fetchTask(taskId: string): Promise<TaskPayload> {
  const response = await fetch(`/api/tasks/${taskId}`);
  const payload = await parseJson<TaskPayload & { error?: string }>(response);
  if (!response.ok) {
    throw new Error(payload.error || "任务状态获取失败");
  }
  return payload;
}

export async function fetchBenchmarkTask(taskId: string): Promise<TaskPayload> {
  const response = await fetch(`/api/benchmark/task/${taskId}`);
  const payload = await parseJson<TaskPayload & { error?: string }>(response);
  if (!response.ok) {
    throw new Error(payload.error || `benchmark task ${taskId} not found`);
  }
  return payload;
}

export function createTask(
  file: File,
  onProgress: (progress: number) => void,
): Promise<TaskPayload> {
  return new Promise((resolve, reject) => {
    const formData = new FormData();
    formData.append("video", file);

    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/tasks");
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) {
        onProgress(
          Math.min(99, Math.round((event.loaded / event.total) * 100)),
        );
      }
    };
    xhr.onload = () => {
      try {
        const payload = JSON.parse(xhr.responseText || "{}") as TaskPayload & {
          error?: string;
        };
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(payload);
          return;
        }
        reject(new Error(payload.error || "上传失败"));
      } catch (error) {
        reject(error);
      }
    };
    xhr.onerror = () => {
      reject(new Error("网络错误，任务提交失败。"));
    };
    xhr.send(formData);
  });
}

export async function sendChatMessage(
  taskId: string,
  question: string,
  segmentId: string | null,
): Promise<ChatApiPayload> {
  const response = await fetch(`/api/tasks/${taskId}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, segmentId }),
  });
  const payload = await parseJson<ChatApiPayload & { error?: string }>(
    response,
  );
  if (!response.ok) {
    throw new Error(payload.error || "问答失败");
  }
  return payload;
}
