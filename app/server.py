from __future__ import annotations

import json
import threading
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.utils import secure_filename

from app.coach import answer_question
from app.config import (
    ALLOWED_EXTENSIONS,
    FRONTEND_ASSET_DIR,
    FRONTEND_BENCHMARK_DIR,
    FRONTEND_DIR,
    FRONTEND_SOURCE_DIR,
    FRONTEND_VENDOR_DIR,
    RUNS_DIR,
)
from app.pipeline import BadmintonAnalysisPipeline

SUPPORTED_IMAGE_EXTENSIONS = ("jpg", "png")


class TaskStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tasks: dict[str, dict[str, Any]] = {}

    def create(self, filename: str) -> dict[str, Any]:
        task_id = uuid.uuid4().hex[:12]
        now = _utc_now()
        task = {
            "id": task_id,
            "filename": filename,
            "status": "queued",
            "stage": "queued",
            "progress": 0.02,
            "message": "任务已创建，等待处理。",
            "error": None,
            "debug": None,
            "result": None,
            "chatHistory": [],
            "createdAt": now,
            "updatedAt": now,
        }
        with self._lock:
            self._tasks[task_id] = task
        return task

    def get(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            task = self._tasks.get(task_id)
            return _copy_task(task) if task else None

    def update(self, task_id: str, **changes: Any) -> None:
        with self._lock:
            task = self._tasks[task_id]
            task.update(changes)
            task["updatedAt"] = _utc_now()

    def append_chat(self, task_id: str, role: str, content: str) -> None:
        with self._lock:
            self._tasks[task_id]["chatHistory"].append({"role": role, "content": content})
            self._tasks[task_id]["updatedAt"] = _utc_now()


def create_app() -> Flask:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    FRONTEND_SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    store = TaskStore()
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024

    @app.get("/api/health")
    def health() -> Any:
        return jsonify({"ok": True, "timestamp": _utc_now()})

    @app.post("/api/telemetry")
    def telemetry() -> Any:
        payload = request.get_json(silent=True) or {}
        events = payload if isinstance(payload, list) else payload.get("events", [payload])
        _append_telemetry_events(events, request.headers.get("User-Agent", ""), request.remote_addr or "")
        return ("", 204)

    @app.post("/api/tasks")
    def create_task() -> Any:
        if "video" not in request.files:
            return jsonify({"error": "missing video file"}), 400
        upload = request.files["video"]
        if not upload.filename:
            return jsonify({"error": "empty filename"}), 400
        extension = Path(upload.filename).suffix.lower()
        if extension not in ALLOWED_EXTENSIONS:
            return jsonify({"error": "unsupported file type"}), 400

        safe_name = secure_filename(upload.filename)
        task = store.create(safe_name)
        task_dir = RUNS_DIR / task["id"]
        uploads_dir = task_dir / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        upload_path = uploads_dir / safe_name
        upload.save(upload_path)

        thread = threading.Thread(target=_run_task, args=(store, task["id"], task_dir, upload_path), daemon=True)
        thread.start()
        return jsonify(store.get(task["id"]))

    @app.get("/api/tasks/<task_id>")
    def get_task(task_id: str) -> Any:
        task = store.get(task_id)
        if not task:
            return jsonify({"error": "task not found"}), 404
        if task.get("status") == "completed" and task.get("result"):
            _ensure_result_media(task_id, task["result"])
            store.update(task_id, result=task["result"])
        return jsonify(task)

    @app.post("/api/tasks/<task_id>/chat")
    def chat(task_id: str) -> Any:
        task = store.get(task_id)
        if not task:
            return jsonify({"error": "task not found"}), 404
        if task["status"] != "completed" or not task.get("result"):
            return jsonify({"error": "task not completed"}), 400
        _ensure_result_media(task_id, task["result"])
        store.update(task_id, result=task["result"])
        payload = request.get_json(silent=True) or {}
        question = str(payload.get("question", "")).strip()
        if not question:
            return jsonify({"error": "empty question"}), 400
        segment_id = payload.get("segmentId")
        store.append_chat(task_id, "user", question)
        response = answer_question(task["result"], question, segment_id, task["chatHistory"])
        store.append_chat(task_id, "assistant", response["answer"])
        task = store.get(task_id)
        return jsonify({"message": response, "chatHistory": task["chatHistory"]})

    @app.get("/api/benchmark/task/<task_id>")
    def benchmark_task(task_id: str) -> Any:
        result_path = RUNS_DIR / task_id / "data" / "result.json"
        if not result_path.exists():
            return jsonify({"error": "benchmark task not found"}), 404
        result = json.loads(result_path.read_text(encoding="utf-8"))
        _ensure_result_media(task_id, result)
        return jsonify(
            {
                "id": task_id,
                "filename": f"{task_id}.mp4",
                "status": "completed",
                "stage": "completed",
                "progress": 1.0,
                "message": "Benchmark task ready.",
                "error": None,
                "debug": None,
                "result": result,
                "chatHistory": [],
                "createdAt": _utc_now(),
                "updatedAt": _utc_now(),
            }
        )

    @app.get("/media/<task_id>/<path:filename>")
    def media(task_id: str, filename: str) -> Any:
        task_dir = RUNS_DIR / task_id / "media"
        return send_from_directory(task_dir, filename)

    @app.get("/assets/<path:filename>")
    def frontend_assets(filename: str) -> Any:
        return _send_frontend_file(
            (
                (FRONTEND_DIR / "assets", filename),
                (FRONTEND_ASSET_DIR, filename),
            )
        )

    @app.get("/vendor/<path:filename>")
    def frontend_vendor(filename: str) -> Any:
        return _send_frontend_file(((FRONTEND_VENDOR_DIR, filename),))

    @app.get("/benchmarks/<path:filename>")
    def frontend_benchmarks(filename: str) -> Any:
        return _send_frontend_file(((FRONTEND_BENCHMARK_DIR, filename),))

    @app.get("/", defaults={"path": ""})
    @app.get("/<path:path>")
    def spa(path: str) -> Any:
        index_path = FRONTEND_DIR / "index.html"
        if not index_path.exists():
            return ("Frontend build missing. Run `npm run build` before starting Flask.", 503)
        requested = FRONTEND_DIR / path
        if path and requested.exists() and requested.is_file():
            return send_from_directory(FRONTEND_DIR, path)
        return send_from_directory(FRONTEND_DIR, "index.html")

    return app


def _run_task(store: TaskStore, task_id: str, task_dir: Path, upload_path: Path) -> None:
    store.update(task_id, status="running", stage="queued", progress=0.04, message="任务开始执行。")

    def callback(payload: dict[str, Any]) -> None:
        store.update(task_id, status="running", **payload)

    try:
        pipeline = BadmintonAnalysisPipeline(task_id, task_dir, callback)
        result = pipeline.run(upload_path)
        store.update(task_id, status="completed", stage="completed", progress=1.0, message="分析完成。", result=result)
    except Exception as exc:
        store.update(
            task_id,
            status="failed",
            stage="failed",
            progress=1.0,
            message="分析失败。",
            error=str(exc),
            debug=traceback.format_exc(),
        )


def _normalize_frame_ext(frame_ext: Any, default: str = "jpg") -> str:
    candidate = str(frame_ext or "").strip().lower().lstrip(".")
    if candidate == "jpeg":
        candidate = "jpg"
    if candidate in SUPPORTED_IMAGE_EXTENSIONS:
        return candidate
    fallback = str(default or "").strip().lower().lstrip(".")
    if fallback == "jpeg":
        fallback = "jpg"
    return fallback if fallback in SUPPORTED_IMAGE_EXTENSIONS else "jpg"


def _frame_ext_candidates(preferred: str) -> list[str]:
    normalized = _normalize_frame_ext(preferred)
    return [normalized, *(ext for ext in SUPPORTED_IMAGE_EXTENSIONS if ext != normalized)]


def _detect_existing_frame_ext(frames_dir: Path, frame_pad: int, frame_index: int = 0) -> str | None:
    for ext in SUPPORTED_IMAGE_EXTENSIONS:
        candidate = frames_dir / f"{frame_index:0{frame_pad}d}.{ext}"
        if candidate.exists():
            return ext
    return None


def _detect_preview_name(media_dir: Path) -> str | None:
    for ext in SUPPORTED_IMAGE_EXTENSIONS:
        candidate = media_dir / f"preview.{ext}"
        if candidate.exists():
            return candidate.name
    return None


def _encode_image_bytes(image: Any, frame_ext: str) -> bytes | None:
    import cv2

    normalized = _normalize_frame_ext(frame_ext)
    ok, encoded = cv2.imencode(f".{normalized}", image)
    if not ok or encoded is None:
        return None
    return encoded.tobytes()


def _write_frame_image(frame_path: Path, frame: Any, frame_ext: str) -> bool:
    payload = _encode_image_bytes(frame, frame_ext)
    if payload is None:
        return False
    try:
        frame_path.parent.mkdir(parents=True, exist_ok=True)
        frame_path.write_bytes(payload)
        return True
    except OSError:
        return False


def _resolve_frame_ext(frame: Any, preferred: str) -> str:
    for ext in _frame_ext_candidates(preferred):
        if _encode_image_bytes(frame, ext) is not None:
            return ext
    raise RuntimeError("当前环境无法编码帧图像（jpg/png）。")



def _ensure_result_media(task_id: str, result: dict[str, Any]) -> None:
    media = result.setdefault("media", {})
    if _needs_media_repair(task_id, result):
        try:
            media = _repair_task_media(task_id, result)
            result["media"] = media
            _write_result(task_id, result)
        except Exception:
            media = result.setdefault("media", {})

    media_dir = RUNS_DIR / task_id / "media"
    frame_pad = int(media.get("framePad", 6) or 6)
    frame_ext = _normalize_frame_ext(media.get("frameExt"), default="")
    if not frame_ext:
        frame_ext = _detect_existing_frame_ext(media_dir / "frames" / "overlay", frame_pad) or "jpg"
    media["frameExt"] = frame_ext

    preview_name = Path(str(media.get("previewImage", ""))).name
    if not preview_name or not (media_dir / preview_name).exists():
        preview_name = _detect_preview_name(media_dir) or "preview.jpg"
    media["previewImage"] = f"/media/{task_id}/{preview_name}"

    media.setdefault("framesBase", f"/media/{task_id}/frames")
    media.setdefault(
        "frameSources",
        {
            "input": f"/media/{task_id}/frames/input",
            "overlay": f"/media/{task_id}/frames/overlay",
            "stick": f"/media/{task_id}/frames/stick",
            "corrected": f"/media/{task_id}/frames/corrected",
            "corrected_overlay": f"/media/{task_id}/frames/corrected_overlay",
        },
    )
    _ensure_input_frames(task_id, frame_pad, frame_ext)
    for segment in result.get("analysis", {}).get("segments", []):
        for frame in segment.get("keyFrames", []):
            frame["imageUrl"] = f"/media/{task_id}/frames/overlay/{int(frame.get('frameIndex', 0)):0{frame_pad}d}.{frame_ext}"


def _needs_media_repair(task_id: str, result: dict[str, Any]) -> bool:
    media = result.get("media", {})
    if int(media.get("mediaVersion", 0) or 0) < 2:
        return True
    media_dir = RUNS_DIR / task_id / "media"
    required = [
        media_dir / "input_browser.mp4",
        media_dir / "overlay_browser.mp4",
        media_dir / "stick_browser.mp4",
        media_dir / "corrected_stick_browser.mp4",
        media_dir / "corrected_overlay_browser.mp4",
    ]
    if any(not path.exists() for path in required):
        return True
    frame_pad = int(media.get("framePad", 6) or 6)
    overlay_frames_dir = media_dir / "frames" / "overlay"
    expected_ext = _normalize_frame_ext(media.get("frameExt"), default="")
    if expected_ext:
        first_frame = overlay_frames_dir / f"{0:0{frame_pad}d}.{expected_ext}"
        if first_frame.exists():
            return False
    detected_ext = _detect_existing_frame_ext(overlay_frames_dir, frame_pad)
    if detected_ext:
        media["frameExt"] = detected_ext
        return False
    return True


def _repair_task_media(task_id: str, result: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    from app.pipeline import BadmintonAnalysisPipeline, VideoMetadata

    task_dir = RUNS_DIR / task_id
    media_dir = task_dir / "media"
    data_dir = task_dir / "data"
    pose2d = np.load(data_dir / "pose2d.npy")
    corrected_path = data_dir / "pose2d_corrected.npy"
    corrected = np.load(corrected_path) if corrected_path.exists() else pose2d.copy()
    metadata_payload = result.get("metadata", {})
    preview_name = Path(str(result.get("media", {}).get("previewImage", ""))).name
    if not preview_name:
        preview_name = _detect_preview_name(media_dir) or "preview.jpg"
    metadata = VideoMetadata(
        width=int(metadata_payload.get("width", 0) or 0),
        height=int(metadata_payload.get("height", 0) or 0),
        fps=float(metadata_payload.get("fps", 25.0) or 25.0),
        frame_count=int(metadata_payload.get("frameCount", pose2d.shape[0]) or pose2d.shape[0]),
        sample_stride=1,
        sample_indices=[0],
        input_video=media_dir / "input.mp4",
        normalized_video=media_dir / "input.mp4",
        analysis_video=media_dir / "analysis.mp4",
        preview_image=media_dir / preview_name,
    )
    pipeline = BadmintonAnalysisPipeline(task_id, task_dir, lambda _payload: None)
    return pipeline._render_outputs(metadata, pose2d, corrected, result.get("analysis", {}))


def _write_result(task_id: str, result: dict[str, Any]) -> None:
    result_path = RUNS_DIR / task_id / "data" / "result.json"
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def _ensure_input_frames(task_id: str, frame_pad: int, frame_ext: str) -> None:
    media_dir = RUNS_DIR / task_id / "media"
    input_video = media_dir / "input.mp4"
    frames_dir = media_dir / "frames" / "input"
    if _detect_existing_frame_ext(frames_dir, frame_pad) or not input_video.exists():
        return

    frames_dir.mkdir(parents=True, exist_ok=True)

    import cv2

    capture = cv2.VideoCapture(str(input_video))
    if not capture.isOpened():
        return

    preferred_ext = _normalize_frame_ext(frame_ext)
    selected_ext = preferred_ext
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            if frame_index == 0:
                selected_ext = _resolve_frame_ext(frame, preferred_ext)
            target = frames_dir / f"{frame_index:0{frame_pad}d}.{selected_ext}"
            if not _write_frame_image(target, frame, selected_ext):
                break
            frame_index += 1
    finally:
        capture.release()

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _send_frontend_file(candidates: tuple[tuple[Path, str], ...]) -> Any:
    for base_dir, filename in candidates:
        target = base_dir / filename
        if target.exists() and target.is_file():
            return send_from_directory(base_dir, filename)
    return jsonify({"error": "frontend asset not found"}), 404


def _append_telemetry_events(events: list[Any], user_agent: str, remote_addr: str) -> None:
    telemetry_dir = RUNS_DIR / "telemetry"
    telemetry_dir.mkdir(parents=True, exist_ok=True)
    target = telemetry_dir / "frontend-events.jsonl"

    lines: list[str] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        payload = {
            "receivedAt": _utc_now(),
            "remoteAddr": remote_addr,
            "userAgent": user_agent,
            **event,
        }
        lines.append(json.dumps(payload, ensure_ascii=False))

    if lines:
        with target.open("a", encoding="utf-8") as file:
            file.write("\n".join(lines) + "\n")


def _copy_task(task: dict[str, Any] | None) -> dict[str, Any] | None:
    if task is None:
        return None
    return {
        "id": task["id"],
        "filename": task["filename"],
        "status": task["status"],
        "stage": task["stage"],
        "progress": task["progress"],
        "message": task["message"],
        "error": task["error"],
        "debug": task["debug"],
        "result": task["result"],
        "chatHistory": list(task["chatHistory"]),
        "createdAt": task["createdAt"],
        "updatedAt": task["updatedAt"],
    }
