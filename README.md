# 羽毛球智能分析平台

详细操作文档见：`docs/操作文档.md`

一个基于当前仓库 `MotionAGFormer`、`demo/` 姿态脚本和新增 Vue 3 + Vite + TypeScript + Pinia + Flask 应用层的端到端 MVP。

## 能力

- 上传本地 `mp4/mov/m4v` 羽毛球训练视频
- 自动执行视频标准化、抽帧、2D 姿态估计、MotionAGFormer 3D 重建、动作识别与建议生成
- 输出原视频、骨架叠加视频、火柴人视频、纠正骨架视频、纠正叠加视频
- 支持双视频同步播放、逐帧查看、关键帧标注、片段级偏差/风险/建议展示
- 支持围绕本次分析结果做教练问答
- 前端埋点统一走 `frontend/src/lib/analytics.ts`，批量上报到 `/api/telemetry`
- 在单模型约束下支持 `Skill Router + Tool Whitelist + Structured Output`，提升问答可控性
- 如果本机缺少某些运行条件导致现成 2D 模型失败，会自动降级到规则驱动骨架，保证应用仍可跑通

## 目录

- `run_app.py`: 启动入口
- `start.ps1`: 推荐的一键启动脚本
- `start.bat`: 双击友好的启动包装器
- `.env.example`: 环境变量示例文件
- `app/server.py`: Flask API 与任务管理
- `app/pipeline.py`: 视频处理、姿态估计、动作分析、渲染主流程
- `app/coach.py`: 结构化上下文问答，支持可选 OpenAI 回答
- `frontend/`: 本地静态前端资源
- `frontend/src/`: Vue 3 + Vite + TypeScript 前端源码
- `docs/操作文档.md`: 面向使用者的启动和操作说明
- `CONTRIBUTING.md`: 提交规范、PR 流程、协作说明
- `docs/面试模拟稿.md`: 自我介绍、项目介绍、追问应答
- `docs/性能实测操作说明.md`: 性能对比、Chrome DevTools 录制、模板回填说明

## 快速启动

推荐方式：

```powershell
.\start.ps1
```

或直接双击：

```text
start.bat
```

手动方式：

```powershell
npm install
npm run check
npm run build
python -m pip install -i https://pypi.org/simple -r requirements.txt
python run_app.py
```

浏览器打开：`http://127.0.0.1:8000`

## 可选 AI 教练（OpenAI / Kimi）

复制一份环境变量模板：

```powershell
Copy-Item .env.example .env
```

如果你要使用 OpenAI / Codex：

```text
COACH_PROVIDER=openai
# or use COACH_PROVIDER=codex
OPENAI_API_KEY=你的key
OPENAI_MODEL=gpt-4.1-mini
OPENAI_API_BASE=https://api.openai.com/v1
```

如果你要使用 Kimi：

```text
COACH_PROVIDER=kimi
KIMI_API_KEY=你的key
KIMI_MODEL=kimi-k2.5
KIMI_API_BASE=https://api.moonshot.ai/v1
```

之后直接运行：

```powershell
.\start.ps1
```

未设置时，系统会自动回落到本地规则教练回答。`COACH_PROVIDER=auto` 时会优先使用 `OPENAI_API_KEY`，否则在检测到 `KIMI_API_KEY` 时切到 Kimi。
start.ps1 loads `.env` and overrides same-name variables from the current PowerShell session.

## 启动脚本参数

常用参数示例：

```powershell
.\start.ps1 -DryRun
.\start.ps1 -NoBrowser
.\start.ps1 -SkipInstall
.\start.ps1 -ListenHost 0.0.0.0 -Port 8000
```

兼容说明：

- 脚本主参数名为 `-ListenHost`
- 同时兼容旧写法 `-Host`
- 默认访问地址仍是 `http://127.0.0.1:8000`

## 说明

- 当前仓库自带 `demo/lib/checkpoint/pose_hrnet_w48_384x288.pth` 与 `yolov3.weights`，后端会优先复用。
- `MotionAGFormer` 采用 CPU 推理也能运行，但完整视频分析耗时会明显高于 GPU。
- 为了控制 CPU 耗时，后端会先把视频采样到较低分析帧率，再把姿态结果插值回完整帧序列。
- 所有任务结果都输出到 `runs/<task-id>/`。
- 前端埋点日志会追加写入 `runs/telemetry/frontend-events.jsonl`。
- 前端工程脚本包括 `npm run check`、`npm run typecheck`、`npm run lint`、`npm run test`、`npm run format`。
- GitHub Actions 会在提交和 PR 时自动执行前端质量检查，配置见 `.github/workflows/frontend-ci.yml`。
- 仓库已补充 `PR Template`、`Issue Template` 和 Conventional Commits 约定，协作入口见 `CONTRIBUTING.md`。
# badminton
