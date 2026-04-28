from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import imageio_ffmpeg
import numpy as np
import torch
import torch.nn as nn

from app.config import CHECKPOINT_PATH, DEMO_DIR, MAX_RENDER_WIDTH, MAX_SEGMENTS, TARGET_ANALYSIS_FPS


SKELETON_EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (0, 4),
    (4, 5),
    (5, 6),
    (0, 7),
    (7, 8),
    (8, 9),
    (9, 10),
    (8, 11),
    (11, 12),
    (12, 13),
    (8, 14),
    (14, 15),
    (15, 16),
]
LEFT_EDGES = {0, 1, 2, 13, 14, 15}
ACTION_LABELS = {
    "clear": "高远球",
    "smash": "杀球",
    "footwork": "步伐",
    "net_shot": "网前小球",
    "backhand_clear": "反手高远球",
}
ACTION_LABELS_EN = {
    "clear": "Clear",
    "smash": "Smash",
    "footwork": "Footwork",
    "net_shot": "Net Shot",
    "backhand_clear": "Backhand Clear",
}
KEYFRAME_LABELS_EN = {
    "??": "Ready",
    "??": "Impact",
    "??": "Recovery",
}
ACTION_TEMPLATES = {
    "clear": {
        "overhead_contact": (0.55, 1.55),
        "arm_extension_ratio": (0.82, 1.08),
        "stance_width_ratio": (1.0, 1.8),
        "balance_offset": (0.0, 0.55),
        "elbow_height_ratio": (0.05, 0.65),
        "cross_body_ratio": (0.0, 0.25),
    },
    "smash": {
        "overhead_contact": (0.75, 1.75),
        "arm_extension_ratio": (0.84, 1.08),
        "stance_width_ratio": (1.15, 2.0),
        "balance_offset": (0.0, 0.55),
        "elbow_height_ratio": (0.12, 0.8),
        "cross_body_ratio": (0.0, 0.2),
    },
    "footwork": {
        "stance_width_ratio": (1.2, 2.4),
        "balance_offset": (0.0, 0.5),
        "knee_flex_deg": (105.0, 165.0),
        "footwork_intensity": (1.6, 5.0),
    },
    "net_shot": {
        "stance_width_ratio": (1.15, 2.1),
        "balance_offset": (0.0, 0.45),
        "knee_flex_deg": (95.0, 155.0),
        "overhead_contact": (-0.1, 0.6),
        "hip_drop_ratio": (1.0, 1.9),
    },
    "backhand_clear": {
        "overhead_contact": (0.4, 1.35),
        "arm_extension_ratio": (0.78, 1.05),
        "balance_offset": (0.0, 0.6),
        "cross_body_ratio": (0.18, 1.0),
        "elbow_height_ratio": (-0.05, 0.55),
    },
}


@dataclass
class VideoMetadata:
    width: int
    height: int
    fps: float
    frame_count: int
    sample_stride: int
    sample_indices: list[int]
    input_video: Path
    normalized_video: Path
    analysis_video: Path
    preview_image: Path


class BadmintonAnalysisPipeline:
    _model: torch.nn.Module | None = None
    _model_lock = threading.Lock()
    _inference_lock = threading.Lock()
    _image_extensions = ("jpg", "png")

    def __init__(self, task_id: str, task_dir: Path, progress_callback: Callable[[dict[str, Any]], None]):
        self.task_id = task_id
        self.task_dir = task_dir
        self.progress_callback = progress_callback
        self.media_dir = self.task_dir / "media"
        self.frames_dir = self.media_dir / "frames"
        self.keyframes_dir = self.media_dir / "keyframes"
        self.data_dir = self.task_dir / "data"
        frame_dirs = ["input", "overlay", "stick", "corrected", "corrected_overlay"]
        for path in [self.media_dir, *(self.frames_dir / name for name in frame_dirs), self.keyframes_dir, self.data_dir]:
            path.mkdir(parents=True, exist_ok=True)

    @classmethod
    def _normalize_image_ext(cls, extension: str | None) -> str:
        candidate = (extension or "jpg").strip().lower().lstrip(".")
        if candidate == "jpeg":
            candidate = "jpg"
        return candidate if candidate in cls._image_extensions else "jpg"

    def _encode_image_bytes(self, image: np.ndarray, extension: str) -> bytes | None:
        normalized = self._normalize_image_ext(extension)
        ok, encoded = cv2.imencode(f".{normalized}", image)
        if not ok or encoded is None:
            return None
        return encoded.tobytes()

    def _select_image_ext(self, image: np.ndarray, preferred: str = "jpg") -> str:
        preferred_ext = self._normalize_image_ext(preferred)
        candidates = [preferred_ext, *(ext for ext in self._image_extensions if ext != preferred_ext)]
        for ext in candidates:
            if self._encode_image_bytes(image, ext) is not None:
                return ext
        raise RuntimeError("当前环境无法编码帧图像（jpg/png）。")

    def _write_image(self, image_path: Path, image: np.ndarray, extension: str) -> bool:
        payload = self._encode_image_bytes(image, extension)
        if payload is None:
            return False
        try:
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image_path.write_bytes(payload)
            return True
        except OSError:
            return False

    def _write_image_with_fallback(self, image_base_path: Path, image: np.ndarray, preferred: str = "jpg") -> Path:
        preferred_ext = self._normalize_image_ext(preferred)
        candidates = [preferred_ext, *(ext for ext in self._image_extensions if ext != preferred_ext)]
        for ext in candidates:
            target = image_base_path.with_suffix(f".{ext}")
            if self._write_image(target, image, ext):
                return target
        raise RuntimeError(f"无法写入图像文件：{image_base_path.name}")

    def run(self, input_video: Path) -> dict[str, Any]:
        metadata = self._prepare_video(input_video)
        pose2d, pose_meta = self._estimate_pose_2d(metadata)
        pose3d = self._estimate_pose_3d(pose2d, metadata)
        analysis = self._analyze_motion(pose2d, pose3d, metadata, pose_meta)
        corrected = self._generate_corrected_pose(pose2d, analysis, metadata)
        media = self._render_outputs(metadata, pose2d, corrected, analysis)
        np.save(self.data_dir / "pose2d.npy", pose2d)
        np.save(self.data_dir / "pose3d.npy", pose3d)
        np.save(self.data_dir / "pose2d_corrected.npy", corrected)
        result = {
            "taskId": self.task_id,
            "metadata": {
                "fps": round(metadata.fps, 2),
                "frameCount": metadata.frame_count,
                "width": metadata.width,
                "height": metadata.height,
                "poseSource": pose_meta["source"],
                "usedFallbackPose": pose_meta["usedFallbackPose"],
                "poseError": pose_meta.get("reason"),
            },
            "analysis": analysis,
            "media": media,
        }
        with open(self.data_dir / "result.json", "w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
        self._update("completed", 1.0, "分析结果已生成。")
        return result

    def _prepare_video(self, input_video: Path) -> VideoMetadata:
        self._update("preparing", 0.08, "正在标准化视频并抽取分析帧。")
        capture = cv2.VideoCapture(str(input_video))
        if not capture.isOpened():
            raise RuntimeError("无法打开上传视频。")

        source_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        source_fps = float(source_fps if source_fps > 0 else 25.0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if width <= 0 or height <= 0:
            raise RuntimeError("无法读取视频尺寸。")

        scale = min(1.0, MAX_RENDER_WIDTH / float(width))
        render_width = int(round(width * scale))
        render_height = int(round(height * scale))
        sample_stride = max(1, int(round(source_fps / TARGET_ANALYSIS_FPS)))
        analysis_fps = max(4.0, source_fps / sample_stride)

        normalized_video = self.media_dir / "input.mp4"
        analysis_video = self.media_dir / "analysis.mp4"
        preview_image_base = self.media_dir / "preview"
        preview_image = preview_image_base.with_suffix(".jpg")
        preview_ext = "jpg"
        full_writer = cv2.VideoWriter(str(normalized_video), cv2.VideoWriter_fourcc(*"mp4v"), source_fps, (render_width, render_height))
        sample_writer = cv2.VideoWriter(str(analysis_video), cv2.VideoWriter_fourcc(*"mp4v"), analysis_fps, (render_width, render_height))

        sample_indices: list[int] = []
        frame_count = 0
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            if scale != 1.0:
                frame = cv2.resize(frame, (render_width, render_height), interpolation=cv2.INTER_AREA)
            full_writer.write(frame)
            if frame_count % sample_stride == 0:
                sample_writer.write(frame)
                sample_indices.append(frame_count)
            if frame_count == 0:
                preview_image = self._write_image_with_fallback(preview_image_base, frame, preferred=preview_ext)
                preview_ext = preview_image.suffix.lstrip(".")
            frame_count += 1
            if frame_count % 20 == 0:
                self._update("preparing", 0.08 + min(frame_count / max(frame_count + 40, 60), 1.0) * 0.12, f"已标准化 {frame_count} 帧。")

        capture.release()
        full_writer.release()
        sample_writer.release()
        if frame_count == 0:
            raise RuntimeError("上传视频为空。")
        if not sample_indices:
            sample_indices = [0]
        return VideoMetadata(
            width=render_width,
            height=render_height,
            fps=source_fps,
            frame_count=frame_count,
            sample_stride=sample_stride,
            sample_indices=sample_indices,
            input_video=input_video,
            normalized_video=normalized_video,
            analysis_video=analysis_video,
            preview_image=preview_image,
        )

    def _estimate_pose_2d(self, metadata: VideoMetadata) -> tuple[np.ndarray, dict[str, Any]]:
        self._update("estimating_pose", 0.24, "正在运行 2D 姿态估计。")
        try:
            pose2d = self._estimate_pose_with_demo(metadata)
            pose2d = self._smooth_keypoints(pose2d)
            return pose2d, {"source": "HRNet + YOLOv3 + MotionAGFormer", "usedFallbackPose": False}
        except Exception as exc:
            pose2d = self._estimate_pose_fallback(metadata)
            pose2d = self._smooth_keypoints(pose2d)
            return pose2d, {"source": "Fallback skeleton generator", "usedFallbackPose": True, "reason": str(exc)}

    def _estimate_pose_with_demo(self, metadata: VideoMetadata) -> np.ndarray:
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        demo_root = str(DEMO_DIR.resolve())
        if demo_root not in sys.path:
            sys.path.insert(0, demo_root)
        with self._inference_lock:
            from lib.hrnet.gen_kpts import gen_video_kpts
            from lib.preprocess import h36m_coco_format, revise_kpts

            keypoints, scores = gen_video_kpts(str(metadata.analysis_video), det_dim=416, num_peroson=1, gen_output=True)
        if not isinstance(keypoints, np.ndarray) or keypoints.size == 0:
            raise RuntimeError("2D pose estimator returned empty keypoints")
        keypoints, scores, valid_frames = h36m_coco_format(keypoints, scores)
        if keypoints.size == 0:
            raise RuntimeError("Pose conversion to H36M returned no frames")
        keypoints = revise_kpts(keypoints, scores, valid_frames)[0]
        scores = scores[0]
        pose = np.concatenate([keypoints, np.clip(scores, 0.05, 1.0)[..., None]], axis=-1)
        pose = np.nan_to_num(pose, nan=0.0, posinf=0.0, neginf=0.0)
        return self._upsample_keypoints(pose, metadata.sample_indices, metadata.frame_count)

    def _estimate_pose_fallback(self, metadata: VideoMetadata) -> np.ndarray:
        self._update("estimating_pose", 0.28, "未能使用现成 2D 模型，切换到规则驱动骨架估计。")
        capture = cv2.VideoCapture(str(metadata.analysis_video))
        if not capture.isOpened():
            raise RuntimeError("无法打开分析视频。")
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        poses = []
        previous_bbox: tuple[int, int, int, int] | None = None
        previous_gray: np.ndarray | None = None
        frame_index = 0
        sample_total = max(len(metadata.sample_indices), 1)
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            motion = 0.0
            if previous_gray is not None:
                diff = cv2.absdiff(previous_gray, gray)
                motion = float(np.clip(diff.mean() / 28.0, 0.0, 1.0))
            bbox = None
            if frame_index % 3 == 0:
                rects, weights = hog.detectMultiScale(frame, winStride=(8, 8), padding=(16, 16), scale=1.05)
                if len(rects):
                    best_index = int(np.argmax(weights))
                    x, y, w, h = rects[best_index]
                    bbox = (int(x), int(y), int(w), int(h))
            if bbox is None:
                bbox = previous_bbox or self._default_bbox(metadata.width, metadata.height)
            previous_bbox = bbox
            phase = frame_index / max(sample_total - 1, 1)
            poses.append(self._synthesize_pose(frame.shape[1], frame.shape[0], bbox, phase, motion))
            previous_gray = gray
            frame_index += 1
        capture.release()
        if not poses:
            raise RuntimeError("规则骨架估计也失败了。")
        pose = np.stack(poses, axis=0)
        return self._upsample_keypoints(pose, metadata.sample_indices, metadata.frame_count)

    def _estimate_pose_3d(self, pose2d: np.ndarray, metadata: VideoMetadata) -> np.ndarray:
        self._update("lifting_3d", 0.44, "正在运行 MotionAGFormer 进行 3D 重建。")
        model = self._load_motion_model()
        clips = self._split_clips(pose2d)
        predictions = np.zeros((metadata.frame_count, 17, 3), dtype=np.float32)
        counts = np.zeros((metadata.frame_count, 1, 1), dtype=np.float32)
        with self._inference_lock:
            with torch.no_grad():
                for clip_index, (clip, mapping) in enumerate(clips):
                    clip_norm = self._normalize_screen_coordinates(clip, metadata.width, metadata.height)
                    clip_flip = self._flip_data(clip_norm)
                    tensor = torch.from_numpy(clip_norm[None].astype(np.float32))
                    tensor_flip = torch.from_numpy(clip_flip[None].astype(np.float32))
                    output = model(tensor).cpu().numpy()
                    output_flip = self._flip_data(model(tensor_flip).cpu().numpy())
                    output = (output + output_flip) * 0.5
                    output[:, :, 0, :] = 0.0
                    output_clip = output[0]
                    output_clip = output_clip - output_clip[:, :1, :]
                    scale = np.max(np.linalg.norm(output_clip.reshape(-1, 3), axis=-1))
                    if scale > 1e-6:
                        output_clip = output_clip / scale
                    for local_index, global_index in enumerate(mapping):
                        predictions[global_index] += output_clip[local_index]
                        counts[global_index] += 1.0
                    self._update("lifting_3d", 0.44 + ((clip_index + 1) / len(clips)) * 0.12, f"已完成 {clip_index + 1}/{len(clips)} 个 3D 片段。")
        counts[counts == 0] = 1.0
        return predictions / counts

    @classmethod
    def _load_motion_model(cls) -> torch.nn.Module:
        with cls._model_lock:
            if cls._model is not None:
                return cls._model
            from model.MotionAGFormer import MotionAGFormer

            args = dict(
                n_layers=26,
                dim_in=3,
                dim_feat=64,
                dim_rep=512,
                dim_out=3,
                mlp_ratio=4,
                act_layer=nn.GELU,
                attn_drop=0.0,
                drop=0.0,
                drop_path=0.0,
                use_layer_scale=True,
                layer_scale_init_value=0.00001,
                use_adaptive_fusion=True,
                num_heads=8,
                qkv_bias=False,
                qkv_scale=None,
                hierarchical=False,
                use_temporal_similarity=True,
                neighbour_num=2,
                temporal_connection_len=1,
                use_tcn=False,
                graph_only=False,
                n_frames=81,
                use_hierarchical_attn=False,
                use_skeleton_guided_mlp=False,
                use_skeleton_guided_fusion=False,
                use_skeleton_aware_pos_embed=False,
                use_temporal_pos_embed=False,
            )
            model = MotionAGFormer(**args)
            checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
            state_dict = OrderedDict((key.removeprefix("module."), value) for key, value in checkpoint["model"].items())
            model.load_state_dict(state_dict, strict=True)
            model.eval()
            cls._model = model
            return model

    def _analyze_motion(self, pose2d: np.ndarray, pose3d: np.ndarray, metadata: VideoMetadata, pose_meta: dict[str, Any]) -> dict[str, Any]:
        self._update("analyzing", 0.58, "正在识别羽毛球技术动作并生成建议。")
        dominant_side = self._dominant_side(pose2d)
        energy = self._motion_energy(pose2d)
        segments = self._segment_motion(energy, metadata.fps, metadata.frame_count)
        analysed_segments = []
        for idx, (start, end, peak) in enumerate(segments, start=1):
            segment = self._analyse_segment(f"segment-{idx}", start, end, peak, pose2d, pose3d, metadata.fps, dominant_side)
            analysed_segments.append(segment)
        if not analysed_segments:
            mid = metadata.frame_count // 2
            analysed_segments.append(self._analyse_segment("segment-1", max(0, mid - 15), min(metadata.frame_count - 1, mid + 15), mid, pose2d, pose3d, metadata.fps, dominant_side))

        overview_actions = [segment["label"] for segment in analysed_segments]
        summary = self._build_overview_summary(overview_actions, analysed_segments, pose_meta)
        return {
            "overview": {
                "dominantSide": "右手主导" if dominant_side == "right" else "左手主导",
                "summary": summary,
                "topFindings": self._top_findings(analysed_segments),
                "poseMode": "真实姿态推理" if not pose_meta["usedFallbackPose"] else "降级姿态推理",
            },
            "segments": analysed_segments,
        }

    def _analyse_segment(
        self,
        segment_id: str,
        start: int,
        end: int,
        peak: int,
        pose2d: np.ndarray,
        pose3d: np.ndarray,
        fps: float,
        dominant_side: str,
    ) -> dict[str, Any]:
        indices = np.arange(start, end + 1)
        dom = self._dominant_joints(dominant_side)
        torso = self._median_distance(pose2d[indices, 0, :2], pose2d[indices, 8, :2], 1.0)
        shoulder_span = self._median_distance(pose2d[indices, 11, :2], pose2d[indices, 14, :2], torso * 0.35)
        wrist_speed = self._speed_series(pose2d[:, dom["wrist"], :2]) / max(torso, 1.0) * fps
        ankle_speed = (self._speed_series(pose2d[:, 3, :2]) + self._speed_series(pose2d[:, 6, :2])) / 2.0 / max(torso, 1.0) * fps

        impact = int(np.clip(start + int(np.argmax(wrist_speed[start : end + 1])), start, end))
        prep = max(start, impact - max(2, int(round(fps * 0.25))))
        recovery = min(end, impact + max(2, int(round(fps * 0.25))))

        pelvis = pose2d[:, 0, :2]
        thorax = pose2d[:, 8, :2]
        wrist = pose2d[:, dom["wrist"], :2]
        elbow = pose2d[:, dom["elbow"], :2]
        shoulder = pose2d[:, dom["shoulder"], :2]
        ankles_mid_x = (pose2d[:, 3, 0] + pose2d[:, 6, 0]) * 0.5
        support_half = np.abs(pose2d[:, 6, 0] - pose2d[:, 3, 0]) * 0.5 + 1e-6

        overhead_contact = float((thorax[impact, 1] - wrist[impact, 1]) / max(torso, 1.0))
        arm_extension = float(np.linalg.norm(wrist[impact] - shoulder[impact]) / (np.linalg.norm(elbow[impact] - shoulder[impact]) + np.linalg.norm(wrist[impact] - elbow[impact]) + 1e-6))
        stance_width = float(np.linalg.norm(pose2d[impact, 6, :2] - pose2d[impact, 3, :2]) / max(shoulder_span, 1.0))
        balance_offset = float(abs(pelvis[recovery, 0] - ankles_mid_x[recovery]) / support_half[recovery])
        elbow_height = float((shoulder[impact, 1] - elbow[impact, 1]) / max(torso, 1.0))
        cross_body = float(self._cross_body_ratio(pose2d[impact], dominant_side, shoulder_span))
        torso_lean = float(abs(thorax[impact, 0] - pelvis[impact, 0]) / max(torso, 1.0))
        hip_drop = float(((pose2d[impact, 3, 1] + pose2d[impact, 6, 1]) * 0.5 - pelvis[impact, 1]) / max(torso, 1.0))
        knee_flex = float(min(self._joint_angle(pose2d[impact, 1, :2], pose2d[impact, 2, :2], pose2d[impact, 3, :2]), self._joint_angle(pose2d[impact, 4, :2], pose2d[impact, 5, :2], pose2d[impact, 6, :2])))
        footwork_intensity = float(np.percentile(ankle_speed[start : end + 1], 85))
        wrist_speed_peak = float(np.percentile(wrist_speed[start : end + 1], 90))
        contact_height = float((pelvis[impact, 1] - wrist[impact, 1]) / max(torso, 1.0))
        depth_activity = float(np.percentile(np.abs(pose3d[start : end + 1, dom["wrist"], 2] - pose3d[start : end + 1, dom["shoulder"], 2]), 85))
        step_count = int(self._count_speed_peaks(ankle_speed[start : end + 1]))

        features = {
            "overhead_contact": overhead_contact,
            "arm_extension_ratio": arm_extension,
            "stance_width_ratio": stance_width,
            "balance_offset": balance_offset,
            "elbow_height_ratio": elbow_height,
            "cross_body_ratio": cross_body,
            "torso_lean_ratio": torso_lean,
            "hip_drop_ratio": hip_drop,
            "knee_flex_deg": knee_flex,
            "footwork_intensity": footwork_intensity,
            "wrist_speed_peak": wrist_speed_peak,
            "contact_height_ratio": contact_height,
            "depth_activity": depth_activity,
            "step_count": step_count,
        }

        scores = self._score_actions(features)
        label_key, label_score = max(scores.items(), key=lambda item: item[1])
        confidence = self._score_confidence(scores)
        metrics = self._format_metrics(features, label_key)
        deviations, suggestions, risks, correction_hints = self._build_deviations(label_key, features)
        key_frames = [
            {"label": "准备", "frameIndex": prep, "note": "起动与引拍开始建立。"},
            {"label": "击球", "frameIndex": impact, "note": "拍点与速度峰值附近。"},
            {"label": "还原", "frameIndex": recovery, "note": "重心回收与下一拍连接。"},
        ]

        return {
            "id": segment_id,
            "label": ACTION_LABELS[label_key],
            "labelKey": label_key,
            "confidence": round(confidence, 3),
            "confidenceText": f"{int(round(confidence * 100))}%",
            "score": round(label_score, 3),
            "startFrame": int(start),
            "endFrame": int(end),
            "startTime": round(start / max(fps, 1.0), 2),
            "endTime": round(end / max(fps, 1.0), 2),
            "metrics": metrics,
            "deviations": deviations,
            "risks": risks,
            "suggestions": suggestions,
            "keyFrames": key_frames,
            "correctionHints": correction_hints,
            "featureSnapshot": {key: round(float(value), 3) for key, value in features.items()},
        }

    def _generate_corrected_pose(self, pose2d: np.ndarray, analysis: dict[str, Any], metadata: VideoMetadata) -> np.ndarray:
        corrected = pose2d.copy()
        for segment in analysis["segments"]:
            hints = set(segment.get("correctionHints", []))
            if not hints:
                continue
            dominant_side = "right" if segment["featureSnapshot"].get("cross_body_ratio", 0.0) < 0.5 else "left"
            dom = self._dominant_joints(dominant_side)
            start = segment["startFrame"]
            end = segment["endFrame"]
            impact = segment["keyFrames"][1]["frameIndex"]
            frames = np.arange(start, end + 1)
            torso = max(self._median_distance(pose2d[frames, 0, :2], pose2d[frames, 8, :2], 1.0), 1.0)
            sigma = max((end - start + 1) / 5.0, 1.0)
            weights = np.exp(-((frames - impact) ** 2) / (2.0 * sigma * sigma))
            direction = 1.0 if dom["wrist"] == 13 else -1.0
            for local_index, frame_index in enumerate(frames):
                weight = float(weights[local_index])
                if "raise_elbow" in hints:
                    corrected[frame_index, dom["elbow"], 1] -= torso * 0.08 * weight
                    corrected[frame_index, dom["wrist"], 1] -= torso * 0.12 * weight
                if "extend_contact" in hints:
                    vector = corrected[frame_index, dom["wrist"], :2] - corrected[frame_index, dom["shoulder"], :2]
                    length = np.linalg.norm(vector) + 1e-6
                    unit = vector / length
                    corrected[frame_index, dom["elbow"], :2] += unit * torso * 0.03 * weight
                    corrected[frame_index, dom["wrist"], :2] += unit * torso * 0.08 * weight
                if "widen_base" in hints:
                    spread = torso * 0.07 * weight
                    corrected[frame_index, 3, 0] -= spread
                    corrected[frame_index, 2, 0] -= spread * 0.5
                    corrected[frame_index, 6, 0] += spread
                    corrected[frame_index, 5, 0] += spread * 0.5
                if "center_balance" in hints:
                    support_mid = (corrected[frame_index, 3, 0] + corrected[frame_index, 6, 0]) * 0.5
                    shift = (support_mid - corrected[frame_index, 0, 0]) * 0.22 * weight
                    for joint in [0, 7, 8, 9, 10, 11, 14]:
                        corrected[frame_index, joint, 0] += shift
                if "deepen_lunge" in hints:
                    corrected[frame_index, 0, 1] += torso * 0.03 * weight
                    corrected[frame_index, 2, 1] += torso * 0.03 * weight
                    corrected[frame_index, 5, 1] += torso * 0.03 * weight
                    corrected[frame_index, 3, 0] -= direction * torso * 0.02 * weight
                    corrected[frame_index, 6, 0] += direction * torso * 0.02 * weight
                if "open_shoulder" in hints:
                    corrected[frame_index, dom["shoulder"], 0] += direction * torso * 0.02 * weight
                    corrected[frame_index, dom["wrist"], 0] += direction * torso * 0.04 * weight

        corrected[:, :, 0] = np.clip(corrected[:, :, 0], 0.0, metadata.width - 1.0)
        corrected[:, :, 1] = np.clip(corrected[:, :, 1], 0.0, metadata.height - 1.0)
        return corrected

    def _render_outputs(self, metadata: VideoMetadata, pose2d: np.ndarray, corrected: np.ndarray, analysis: dict[str, Any]) -> dict[str, Any]:
        self._update("rendering", 0.72, "???? overlay???????????")
        capture = cv2.VideoCapture(str(metadata.normalized_video))
        if not capture.isOpened():
            raise RuntimeError("????????????")

        output_paths = {
            "input": self.media_dir / "input.mp4",
            "overlay": self.media_dir / "overlay.mp4",
            "stick": self.media_dir / "stick.mp4",
            "corrected_stick": self.media_dir / "corrected_stick.mp4",
            "corrected_overlay": self.media_dir / "corrected_overlay.mp4",
        }
        writers = {
            "overlay": cv2.VideoWriter(str(output_paths["overlay"]), cv2.VideoWriter_fourcc(*"mp4v"), metadata.fps, (metadata.width, metadata.height)),
            "stick": cv2.VideoWriter(str(output_paths["stick"]), cv2.VideoWriter_fourcc(*"mp4v"), metadata.fps, (metadata.width, metadata.height)),
            "corrected_stick": cv2.VideoWriter(str(output_paths["corrected_stick"]), cv2.VideoWriter_fourcc(*"mp4v"), metadata.fps, (metadata.width, metadata.height)),
            "corrected_overlay": cv2.VideoWriter(str(output_paths["corrected_overlay"]), cv2.VideoWriter_fourcc(*"mp4v"), metadata.fps, (metadata.width, metadata.height)),
        }

        frame_pad = 6
        frame_ext = "jpg"
        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok or frame is None or frame_index >= metadata.frame_count:
                break

            segment = self._segment_for_frame(analysis["segments"], frame_index)
            overlay = frame.copy()
            self._draw_pose(overlay, pose2d[frame_index], thickness=3)
            self._draw_segment_badge(overlay, segment, frame_index)

            stick = self._render_pose_canvas(metadata.width, metadata.height, pose2d[frame_index], segment, "Stick View")
            corrected_canvas = self._render_pose_canvas(metadata.width, metadata.height, corrected[frame_index], segment, "Coach View")
            cv2.putText(corrected_canvas, "coach-guided", (24, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 188, 104), 2, cv2.LINE_AA)

            corrected_overlay = frame.copy()
            self._draw_pose(corrected_overlay, corrected[frame_index], thickness=3)
            self._draw_segment_badge(corrected_overlay, segment, frame_index)
            cv2.rectangle(corrected_overlay, (18, 82), (228, 114), (22, 28, 40), -1)
            cv2.rectangle(corrected_overlay, (18, 82), (228, 114), (255, 188, 104), 2)
            cv2.putText(corrected_overlay, "coach-guided", (30, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (248, 244, 232), 2, cv2.LINE_AA)

            writers["overlay"].write(overlay)
            writers["stick"].write(stick)
            writers["corrected_stick"].write(corrected_canvas)
            writers["corrected_overlay"].write(corrected_overlay)

            if frame_index == 0:
                frame_ext = self._select_image_ext(frame, preferred=frame_ext)
                if not metadata.preview_image.exists():
                    metadata.preview_image = self._write_image_with_fallback(
                        self.media_dir / "preview",
                        frame,
                        preferred=metadata.preview_image.suffix.lstrip(".") or frame_ext,
                    )

            frame_name = f"{frame_index:0{frame_pad}d}.{frame_ext}"
            frame_images = {
                "input": frame,
                "overlay": overlay,
                "stick": stick,
                "corrected": corrected_canvas,
                "corrected_overlay": corrected_overlay,
            }
            for frame_kind, frame_image in frame_images.items():
                target_path = self.frames_dir / frame_kind / frame_name
                if not self._write_image(target_path, frame_image, frame_ext):
                    raise RuntimeError(f"无法写入帧图像：{target_path.name}")

            frame_index += 1
            if frame_index % 20 == 0:
                self._update("rendering", 0.72 + (frame_index / metadata.frame_count) * 0.22, f"??? {frame_index}/{metadata.frame_count} ??")

        capture.release()
        for writer in writers.values():
            writer.release()

        transcoded_paths = {
            "input": self._transcode_video_for_browser(output_paths["input"]),
            "overlay": self._transcode_video_for_browser(output_paths["overlay"]),
            "stick": self._transcode_video_for_browser(output_paths["stick"]),
            "corrected_stick": self._transcode_video_for_browser(output_paths["corrected_stick"]),
            "corrected_overlay": self._transcode_video_for_browser(output_paths["corrected_overlay"]),
        }

        for segment in analysis["segments"]:
            for frame in segment["keyFrames"]:
                frame["imageUrl"] = self._media_url(f"frames/overlay/{frame['frameIndex']:0{frame_pad}d}.{frame_ext}")

        return {
            "inputVideo": self._media_url(transcoded_paths["input"].name),
            "overlayVideo": self._media_url(transcoded_paths["overlay"].name),
            "stickVideo": self._media_url(transcoded_paths["stick"].name),
            "correctedStickVideo": self._media_url(transcoded_paths["corrected_stick"].name),
            "correctedOverlayVideo": self._media_url(transcoded_paths["corrected_overlay"].name),
            "correctedVideo": self._media_url(transcoded_paths["corrected_overlay"].name),
            "previewImage": self._media_url(metadata.preview_image.name),
            "framesBase": self._media_url("frames"),
            "frameSources": {
                "input": self._media_url("frames/input"),
                "overlay": self._media_url("frames/overlay"),
                "stick": self._media_url("frames/stick"),
                "corrected": self._media_url("frames/corrected"),
                "corrected_overlay": self._media_url("frames/corrected_overlay"),
            },
            "framePad": frame_pad,
            "frameExt": frame_ext,
            "mediaVersion": 3,
        }

    def _segment_for_frame(self, segments: list[dict[str, Any]], frame_index: int) -> dict[str, Any] | None:
        for segment in segments:
            if segment["startFrame"] <= frame_index <= segment["endFrame"]:
                return segment
        return None

    def _build_overview_summary(self, actions: list[str], segments: list[dict[str, Any]], pose_meta: dict[str, Any]) -> str:
        primary = actions[0] if actions else "综合动作"
        common_deviations = self._top_findings(segments)
        pose_text = "已使用真实姿态链路" if not pose_meta["usedFallbackPose"] else "当前使用降级骨架链路"
        if common_deviations:
            first = common_deviations[0]
            second = common_deviations[1] if len(common_deviations) > 1 else common_deviations[0]
            return f"{pose_text}，本次训练以“{primary}”为主，主要问题集中在 {first}、{second}。"
        return f"{pose_text}，本次训练以“{primary}”为主，建议重点查看击球点、重心和步伐衔接。"

    def _top_findings(self, segments: list[dict[str, Any]]) -> list[str]:
        seen = []
        for segment in segments:
            for deviation in segment.get("deviations", []):
                title = deviation.get("title")
                if title and title not in seen:
                    seen.append(title)
        return seen[:3]

    def _score_actions(self, features: dict[str, float]) -> dict[str, float]:
        overhead = _clamp((features["overhead_contact"] - 0.1) / 1.2, 0.0, 1.0)
        extension = _clamp((features["arm_extension_ratio"] - 0.7) / 0.3, 0.0, 1.0)
        speed = _clamp(features["wrist_speed_peak"] / 7.0, 0.0, 1.0)
        lean = _clamp(features["torso_lean_ratio"] / 0.55, 0.0, 1.0)
        cross = _clamp(features["cross_body_ratio"] / 0.45, 0.0, 1.0)
        footwork = _clamp(features["footwork_intensity"] / 4.0, 0.0, 1.0)
        lunge = _clamp(((features["stance_width_ratio"] - 1.0) / 1.0 + (170.0 - features["knee_flex_deg"]) / 70.0) / 2.0, 0.0, 1.0)
        net_like = _clamp((0.8 - features["overhead_contact"]) / 0.9, 0.0, 1.0) * _clamp((features["hip_drop_ratio"] - 0.9) / 0.9, 0.0, 1.0)
        control = _clamp(1.0 - features["wrist_speed_peak"] / 8.0, 0.0, 1.0)

        return {
            "smash": 0.32 * overhead + 0.22 * speed + 0.18 * lean + 0.16 * extension + 0.12 * (1.0 - cross),
            "clear": 0.34 * overhead + 0.22 * extension + 0.18 * (1.0 - lean) + 0.16 * (1.0 - cross) + 0.10 * _clamp(features["contact_height_ratio"] / 2.0, 0.0, 1.0),
            "backhand_clear": 0.30 * cross + 0.24 * overhead + 0.18 * extension + 0.16 * speed + 0.12 * (1.0 - lean),
            "net_shot": 0.30 * net_like + 0.22 * lunge + 0.18 * control + 0.16 * (1.0 - overhead) + 0.14 * (1.0 - speed),
            "footwork": 0.42 * footwork + 0.22 * lunge + 0.16 * (1.0 - overhead) + 0.10 * (1.0 - extension) + 0.10 * (1.0 - speed),
        }

    def _score_confidence(self, scores: dict[str, float]) -> float:
        values = np.array(list(scores.values()), dtype=np.float32)
        scaled = np.exp(values * 3.0 - np.max(values * 3.0))
        probs = scaled / np.sum(scaled)
        return float(np.max(probs))

    def _format_metrics(self, features: dict[str, float], label_key: str) -> list[dict[str, str]]:
        template = ACTION_TEMPLATES[label_key]
        cards = [
            ("击球高度", "overhead_contact", f"{features['overhead_contact']:.2f}x 躯干"),
            ("手臂伸展", "arm_extension_ratio", f"{features['arm_extension_ratio']:.2f}"),
            ("支撑宽度", "stance_width_ratio", f"{features['stance_width_ratio']:.2f}x 肩宽"),
            ("峰值挥拍速度", "wrist_speed_peak", f"{features['wrist_speed_peak']:.2f} torso/s"),
            ("重心偏移", "balance_offset", f"{features['balance_offset']:.2f}x 支撑半宽"),
        ]
        result = []
        for label, key, value in cards:
            status = "neutral"
            target = template.get(key)
            if target:
                low, high = target
                status = "good" if low <= features[key] <= high else "warning"
            result.append({"label": label, "value": value, "status": status})
        return result

    def _build_deviations(self, label_key: str, features: dict[str, float]) -> tuple[list[dict[str, str]], list[str], list[str], list[str]]:
        template = ACTION_TEMPLATES[label_key]
        deviations: list[dict[str, str]] = []
        suggestions: list[str] = []
        risks: list[str] = []
        correction_hints: list[str] = []

        def add_issue(title: str, detail: str, risk: str, suggestion: str, hint: str) -> None:
            deviations.append({"title": title, "detail": detail, "impact": risk, "suggestion": suggestion})
            if suggestion not in suggestions:
                suggestions.append(suggestion)
            if risk not in risks:
                risks.append(risk)
            if hint not in correction_hints:
                correction_hints.append(hint)

        if "arm_extension_ratio" in template and features["arm_extension_ratio"] < template["arm_extension_ratio"][0]:
            add_issue(
                "击球点偏近身体",
                f"当前手臂伸展只有 {features['arm_extension_ratio']:.2f}，低于模板。",
                "拍头速度释放不完整，肩肘受压会更明显。",
                "准备段先抬肘，再把前臂和手腕往前送出半个前臂长度。",
                "extend_contact",
            )
        if "stance_width_ratio" in template and features["stance_width_ratio"] < template["stance_width_ratio"][0]:
            add_issue(
                "底盘过窄",
                f"当前支撑宽度 {features['stance_width_ratio']:.2f}x 肩宽，低于稳定区间。",
                "转髋效率和二次启动都会被拖慢。",
                "非持拍侧先垫开半步，让双脚宽度至少略大于肩宽。",
                "widen_base",
            )
        if "balance_offset" in template and features["balance_offset"] > template["balance_offset"][1]:
            add_issue(
                "重心回收偏离支撑面",
                f"还原时骨盆偏移达到 {features['balance_offset']:.2f} 倍支撑半宽。",
                "下一拍启动会慢半拍，连续防守时更容易被压住。",
                "还原时先把髋部收回到两脚中点上方，再衔接下一次起动。",
                "center_balance",
            )
        if "elbow_height_ratio" in template and features["elbow_height_ratio"] < template["elbow_height_ratio"][0]:
            add_issue(
                "持拍肘位偏低",
                f"击球前肘位相对肩线偏低，当前比值为 {features['elbow_height_ratio']:.2f}。",
                "拍点下降后，线路容易变平，爆发感不够干净。",
                "引拍时先把肘提到肩线附近，再让前臂完成加速。",
                "raise_elbow",
            )
        if label_key in {"smash", "clear"} and features["overhead_contact"] < template["overhead_contact"][0]:
            add_issue(
                "击球点不够高",
                f"当前击球高度比值 {features['overhead_contact']:.2f}，未达到头上空间。",
                "高点击球不足会直接影响下压角度或高远长度。",
                "提前半步启动，把击球点留在身体前上方而不是头侧。",
                "raise_elbow",
            )
        if label_key in {"smash", "clear"} and features["cross_body_ratio"] > template["cross_body_ratio"][1]:
            add_issue(
                "挥拍路径穿体",
                f"跨体比例达到 {features['cross_body_ratio']:.2f}，挥拍空间偏挤。",
                "肩部代偿会上升，出球点也会更飘。",
                "击球前先打开肩线，让前臂走外侧通道，不要贴着身体硬甩。",
                "open_shoulder",
            )
        if label_key in {"net_shot", "footwork"} and features["knee_flex_deg"] > template["knee_flex_deg"][1]:
            add_issue(
                "下肢缓冲不足",
                f"当前膝角约 {features['knee_flex_deg']:.1f}°，落地和蹬跨偏直。",
                "前场启动会偏硬，制动和回弹都会损失。",
                "跨步到位后让膝盖继续向前送一点，给身体留出缓冲和回弹空间。",
                "deepen_lunge",
            )
        if label_key == "backhand_clear" and features["cross_body_ratio"] < template["cross_body_ratio"][0]:
            add_issue(
                "反手引拍不够成型",
                f"跨体特征只有 {features['cross_body_ratio']:.2f}，反手链条没有充分展开。",
                "会导致反手高远球借不到躯干和前臂的联动。",
                "非持拍肩先让位，拍头从身体侧后方带起，再做前臂甩送。",
                "open_shoulder",
            )
        if not deviations:
            deviations.append(
                {
                    "title": "整体节奏基本完整",
                    "detail": "当前片段主要框架没有明显断裂，问题更多在细节稳定性。",
                    "impact": "继续优化击球点和重心回收，可以进一步提升连续球质量。",
                    "suggestion": "保持准备-击球-还原三段完整录制，再做更细的拍点和步伐微调。",
                }
            )
            suggestions.append("保持准备、击球、还原三段完整，优先稳定节奏，再抠细节。")
            risks.append("当前没有显著高风险错误，但连续多拍时仍要关注重心回收是否及时。")
        return deviations[:4], suggestions[:4], risks[:4], correction_hints

    def _render_pose_canvas(self, width: int, height: int, keypoints: np.ndarray, segment: dict[str, Any] | None, title: str) -> np.ndarray:
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        gradient = np.linspace(0, 1, height, dtype=np.float32)[:, None]
        canvas[:, :, 0] = (28 + gradient * 36).astype(np.uint8)
        canvas[:, :, 1] = (36 + gradient * 52).astype(np.uint8)
        canvas[:, :, 2] = (58 + gradient * 82).astype(np.uint8)
        for x in range(0, width, 80):
            cv2.line(canvas, (x, 0), (x, height), (60, 86, 110), 1)
        for y in range(0, height, 80):
            cv2.line(canvas, (0, y), (width, y), (60, 86, 110), 1)
        self._draw_pose(canvas, keypoints, thickness=4)
        cv2.putText(canvas, title, (24, 42), cv2.FONT_HERSHEY_DUPLEX, 1.0, (244, 242, 232), 2, cv2.LINE_AA)
        if segment:
            segment_text = ACTION_LABELS_EN.get(segment.get("labelKey", ""), "Segment")
            cv2.putText(canvas, segment_text, (24, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 188, 104), 2, cv2.LINE_AA)
        return canvas

    def _draw_pose(self, image: np.ndarray, keypoints: np.ndarray, thickness: int = 3) -> None:
        for edge_index, (start, end) in enumerate(SKELETON_EDGES):
            x1, y1 = keypoints[start, :2].astype(int)
            x2, y2 = keypoints[end, :2].astype(int)
            color = (68, 163, 255) if edge_index in LEFT_EDGES else (255, 145, 92)
            cv2.line(image, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        for joint in keypoints[:, :2].astype(int):
            cv2.circle(image, tuple(joint), max(2, thickness - 1), (229, 244, 208), -1, cv2.LINE_AA)

    def _draw_segment_badge(self, image: np.ndarray, segment: dict[str, Any] | None, frame_index: int) -> None:
        if not segment:
            return
        text = ACTION_LABELS_EN.get(segment.get("labelKey", ""), "Segment")
        for frame in segment.get("keyFrames", []):
            if frame["frameIndex"] == frame_index:
                stage_text = KEYFRAME_LABELS_EN.get(frame.get("label", ""), frame.get("label", "Frame"))
                text = f"{text} / {stage_text}"
                break
        cv2.rectangle(image, (18, 16), (340, 74), (22, 28, 40), -1)
        cv2.rectangle(image, (18, 16), (340, 74), (255, 188, 104), 2)
        cv2.putText(image, text, (32, 54), cv2.FONT_HERSHEY_DUPLEX, 0.85, (248, 244, 232), 2, cv2.LINE_AA)

    def _transcode_video_for_browser(self, source_path: Path) -> Path:
        if source_path.suffix.lower() != ".mp4" or not source_path.exists():
            return source_path
        target_path = source_path.with_name(f"{source_path.stem}_browser.mp4")
        if target_path.exists() and target_path.stat().st_mtime >= source_path.stat().st_mtime and target_path.stat().st_size > 0:
            return target_path
        try:
            ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return source_path
        command = [
            ffmpeg_path,
            "-y",
            "-i",
            str(source_path),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            str(target_path),
        ]
        try:
            subprocess.run(command, check=True, capture_output=True, timeout=180)
        except Exception:
            if target_path.exists():
                target_path.unlink(missing_ok=True)
            return source_path
        return target_path if target_path.exists() and target_path.stat().st_size > 0 else source_path

    def _media_url(self, relative_path: str) -> str:
        relative = relative_path.replace("\\", "/").lstrip("/")
        return f"/media/{self.task_id}/{relative}"

    def _dominant_side(self, pose2d: np.ndarray) -> str:
        wrist_a = np.percentile(self._speed_series(pose2d[:, 13, :2]), 90)
        wrist_b = np.percentile(self._speed_series(pose2d[:, 16, :2]), 90)
        return "right" if wrist_a >= wrist_b else "left"

    def _dominant_joints(self, dominant_side: str) -> dict[str, int]:
        if dominant_side == "right":
            return {"shoulder": 11, "elbow": 12, "wrist": 13}
        return {"shoulder": 14, "elbow": 15, "wrist": 16}

    def _motion_energy(self, pose2d: np.ndarray) -> np.ndarray:
        wrist_a = self._speed_series(pose2d[:, 13, :2])
        wrist_b = self._speed_series(pose2d[:, 16, :2])
        feet = (self._speed_series(pose2d[:, 3, :2]) + self._speed_series(pose2d[:, 6, :2])) * 0.5
        pelvis = self._speed_series(pose2d[:, 0, :2])
        energy = 0.5 * np.maximum(wrist_a, wrist_b) + 0.35 * feet + 0.15 * pelvis
        return self._smooth_1d(energy, kernel=(1, 2, 3, 2, 1))

    def _segment_motion(self, energy: np.ndarray, fps: float, frame_count: int) -> list[tuple[int, int, int]]:
        if frame_count <= 1:
            return [(0, 0, 0)]
        threshold = max(float(np.percentile(energy, 75)), float(energy.mean() + energy.std() * 0.35))
        min_gap = max(10, int(round(fps * 0.7)))
        peaks: list[int] = []
        for index in range(2, len(energy) - 2):
            if energy[index] < threshold:
                continue
            if energy[index] >= max(energy[index - 2 : index + 3]):
                if not peaks or index - peaks[-1] >= min_gap:
                    peaks.append(index)
        if not peaks:
            peaks = [int(np.argmax(energy))]
        peaks = peaks[:MAX_SEGMENTS]
        segments = []
        before = max(8, int(round(fps * 0.55)))
        after = max(10, int(round(fps * 0.85)))
        for peak in peaks:
            start = max(0, peak - before)
            end = min(frame_count - 1, peak + after)
            segments.append((start, end, peak))
        return segments

    def _split_clips(self, pose2d: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        clips = []
        total = pose2d.shape[0]
        if total <= 81:
            mapping = self._resample_indices(total)
            clips.append((pose2d[mapping], mapping))
            return clips
        for start in range(0, total, 81):
            clip = pose2d[start : start + 81]
            if clip.shape[0] == 81:
                mapping = np.arange(start, start + 81)
            else:
                local = self._resample_indices(clip.shape[0])
                mapping = start + local
                clip = clip[local]
            clips.append((clip, mapping))
        return clips

    def _upsample_keypoints(self, pose: np.ndarray, sample_indices: list[int], frame_count: int) -> np.ndarray:
        sample_points = np.asarray(sample_indices, dtype=np.float32)
        if pose.shape[0] != len(sample_points):
            sample_points = np.linspace(0, frame_count - 1, num=pose.shape[0], dtype=np.float32)
        target = np.arange(frame_count, dtype=np.float32)
        upsampled = np.zeros((frame_count, pose.shape[1], pose.shape[2]), dtype=np.float32)
        for joint in range(pose.shape[1]):
            for dim in range(pose.shape[2]):
                upsampled[:, joint, dim] = np.interp(target, sample_points, pose[:, joint, dim])
        return upsampled

    def _smooth_keypoints(self, pose: np.ndarray) -> np.ndarray:
        smoothed = pose.copy()
        kernel = (1, 2, 3, 2, 1)
        for joint in range(pose.shape[1]):
            for dim in range(2):
                smoothed[:, joint, dim] = self._smooth_1d(smoothed[:, joint, dim], kernel)
        return smoothed

    def _smooth_1d(self, values: np.ndarray, kernel: tuple[int, ...]) -> np.ndarray:
        if len(values) < 3:
            return values
        kernel_arr = np.asarray(kernel, dtype=np.float32)
        kernel_arr /= np.sum(kernel_arr)
        padded = np.pad(values, (len(kernel) // 2,), mode="edge")
        return np.convolve(padded, kernel_arr, mode="valid")

    def _speed_series(self, points: np.ndarray) -> np.ndarray:
        if len(points) <= 1:
            return np.zeros(len(points), dtype=np.float32)
        diffs = np.diff(points, axis=0, prepend=points[:1])
        return np.linalg.norm(diffs, axis=-1)

    def _median_distance(self, a: np.ndarray, b: np.ndarray, fallback: float) -> float:
        distances = np.linalg.norm(a - b, axis=-1)
        value = float(np.median(distances))
        return value if value > 1e-6 else fallback

    def _joint_angle(self, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        ba = a - b
        bc = c - b
        denom = np.linalg.norm(ba) * np.linalg.norm(bc)
        if denom < 1e-6:
            return 180.0
        cosine = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
        return math.degrees(math.acos(cosine))

    def _cross_body_ratio(self, frame_pose: np.ndarray, dominant_side: str, shoulder_span: float) -> float:
        middle = float((frame_pose[11, 0] + frame_pose[14, 0]) * 0.5)
        wrist_index = 13 if dominant_side == "right" else 16
        wrist_x = float(frame_pose[wrist_index, 0])
        offset = (middle - wrist_x) if dominant_side == "right" else (wrist_x - middle)
        return max(0.0, offset / max(shoulder_span, 1.0))

    def _count_speed_peaks(self, values: np.ndarray) -> int:
        if len(values) < 5:
            return 1
        threshold = float(np.percentile(values, 70))
        count = 0
        for idx in range(1, len(values) - 1):
            if values[idx] > threshold and values[idx] >= values[idx - 1] and values[idx] >= values[idx + 1]:
                count += 1
        return max(1, count)

    def _normalize_screen_coordinates(self, pose: np.ndarray, width: int, height: int) -> np.ndarray:
        normalized = pose.copy()
        normalized[..., :2] = pose[..., :2] / max(width, 1) * 2.0 - np.array([1.0, height / max(width, 1)], dtype=np.float32)
        return normalized

    def _flip_data(self, data: np.ndarray) -> np.ndarray:
        flipped = np.copy(data)
        flipped[..., 0] *= -1
        left = [1, 2, 3, 14, 15, 16]
        right = [4, 5, 6, 11, 12, 13]
        flipped[..., left + right, :] = flipped[..., right + left, :]
        return flipped

    def _resample_indices(self, length: int) -> np.ndarray:
        if length <= 1:
            return np.zeros(81, dtype=np.int32)
        values = np.linspace(0, length, num=81, endpoint=False)
        indices = np.floor(values)
        return np.clip(indices, 0, length - 1).astype(np.int32)

    def _default_bbox(self, width: int, height: int) -> tuple[int, int, int, int]:
        box_width = int(width * 0.36)
        box_height = int(height * 0.78)
        x = int(width * 0.5 - box_width * 0.5)
        y = int(height * 0.12)
        return x, y, box_width, box_height

    def _synthesize_pose(self, width: int, height: int, bbox: tuple[int, int, int, int], phase: float, motion: float) -> np.ndarray:
        x, y, w, h = bbox
        phase_wave = math.sin(phase * math.pi)
        swing = math.sin(phase * math.pi * 1.6)
        step = math.sin(phase * math.pi * 2.2)
        points = np.array(
            [
                [0.50, 0.68],
                [0.42, 0.73],
                [0.39, 0.85],
                [0.36, 0.98],
                [0.58, 0.73],
                [0.61, 0.85],
                [0.64, 0.98],
                [0.50, 0.56],
                [0.50, 0.42],
                [0.50, 0.26],
                [0.50, 0.12],
                [0.40, 0.42],
                [0.32, 0.52],
                [0.26, 0.66],
                [0.60, 0.42],
                [0.68, 0.52],
                [0.74, 0.66],
            ],
            dtype=np.float32,
        )
        lift = 0.24 * phase_wave + 0.08 * motion
        points[11, 1] -= lift * 0.35
        points[12, 1] -= lift * 0.85
        points[13, 1] -= lift * 1.25
        points[13, 0] += 0.18 * swing
        points[12, 0] += 0.10 * swing
        points[3, 0] -= 0.05 * step
        points[6, 0] += 0.05 * step
        points[2, 1] += 0.05 * motion
        points[5, 1] += 0.05 * motion
        points[:, 0] = x + points[:, 0] * w
        points[:, 1] = y + points[:, 1] * h
        confidence = np.full((17, 1), 0.48 + motion * 0.25, dtype=np.float32)
        pose = np.concatenate([points, confidence], axis=-1)
        pose[:, 0] = np.clip(pose[:, 0], 0, width - 1)
        pose[:, 1] = np.clip(pose[:, 1], 0, height - 1)
        return pose

    def _update(self, stage: str, progress: float, message: str) -> None:
        self.progress_callback({"stage": stage, "progress": round(float(progress), 3), "message": message})


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))

