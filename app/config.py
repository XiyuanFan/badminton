import os
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT_DIR / "runs"
FRONTEND_SOURCE_DIR = ROOT_DIR / "frontend"
FRONTEND_DIR = FRONTEND_SOURCE_DIR / "dist"
FRONTEND_BENCHMARK_DIR = FRONTEND_SOURCE_DIR / "benchmarks"
FRONTEND_ASSET_DIR = FRONTEND_SOURCE_DIR / "assets"
FRONTEND_VENDOR_DIR = FRONTEND_SOURCE_DIR / "vendor"
DEMO_DIR = ROOT_DIR / "demo"
CHECKPOINT_DIR = ROOT_DIR / "checkpoint"
CHECKPOINT_PATH = CHECKPOINT_DIR / "motionagformer-s-h36m.pth.tr"

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".m4v"}
MAX_RENDER_WIDTH = 960
TARGET_ANALYSIS_FPS = 12.0
MAX_SEGMENTS = 3

COACH_PROVIDER = os.getenv("COACH_PROVIDER", "auto").strip().lower()
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "https://openapi.cloud-ai.cn/v1")
OPENAI_DEFAULT_MODEL = "minimax-m2.5"
KIMI_API_BASE = os.getenv("KIMI_API_BASE", "https://api.moonshot.ai/v1")
KIMI_DEFAULT_MODEL = "kimi-k2.5"
