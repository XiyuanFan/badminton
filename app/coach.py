from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

from app.config import COACH_PROVIDER, KIMI_API_BASE, KIMI_DEFAULT_MODEL, OPENAI_API_BASE, OPENAI_DEFAULT_MODEL


ACTION_REASON_MAP = {
    "高远球": "拍点偏高、挥拍轨迹完整，且还原阶段更偏向拉开空间而不是直接下压。",
    "杀球": "持拍手速度峰值高、拍点靠前且躯干前送明显，符合下压攻击动作特征。",
    "步伐": "下肢位移和重心转移占主导，手臂挥拍信号弱于脚下调整信号。",
    "网前小球": "动作幅度较小、前场蹬跨更明显，拍点较低且控制导向强于爆发导向。",
    "反手高远球": "击球点存在明显跨体特征，且挥拍链条更依赖前臂与躯干补偿。",
}

ACTION_DRILL_MAP = {
    "高远球": "做后场定点高远球影子挥拍，先固定准备位和击球点，再逐步加步伐。",
    "杀球": "做三点起动接杀球影子挥拍，每次只盯拍点是否留在身体前上方。",
    "步伐": "做米字步或前后场折返，每组只关注支撑宽度和还原速度。",
    "网前小球": "做前场蹬跨停稳练习，先保证落地缓冲和拍面控制，再追求细腻手感。",
    "反手高远球": "做反手引拍到甩送的分解练习，先把非持拍肩让开，再衔接前臂发力。",
}

ACKNOWLEDGEMENT_WORDS = {
    "嗯",
    "嗯嗯",
    "好",
    "好的",
    "知道了",
    "明白了",
    "收到",
    "继续",
    "然后呢",
    "展开说说",
    "详细说说",
    "还有呢",
    "下一步呢",
}

SKILL_CONFIGS: dict[str, dict[str, Any]] = {
    "technique_diagnosis": {
        "keywords": [
            "为什么",
            "判定",
            "依据",
            "证据",
            "识别",
            "动作",
            "问题",
            "偏差",
            "分析",
            "diagnosis",
            "diagnose",
            "why",
        ],
        "tools": ["overview", "selected_segment", "metrics", "deviations", "risks", "key_frames", "recent_history"],
        "goal": "解释当前动作问题、给出证据和优先修正点。",
    },
    "training_plan": {
        "keywords": [
            "训练",
            "练习",
            "计划",
            "组数",
            "频次",
            "多久",
            "先练",
            "怎么练",
            "drill",
            "plan",
            "training",
        ],
        "tools": ["overview", "selected_segment", "suggestions", "risks", "metrics", "recent_history"],
        "goal": "给出可执行训练计划，突出动作口令和训练节奏。",
    },
    "risk_alert": {
        "keywords": [
            "风险",
            "受伤",
            "危险",
            "伤病",
            "代偿",
            "疼",
            "不舒服",
            "risk",
            "injury",
        ],
        "tools": ["selected_segment", "risks", "deviations", "suggestions", "recent_history"],
        "goal": "识别风险来源并给出优先规避建议。",
    },
    "frame_explainer": {
        "keywords": [
            "关键帧",
            "哪一帧",
            "看哪里",
            "准备",
            "击球",
            "还原",
            "时间轴",
            "frame",
        ],
        "tools": ["selected_segment", "key_frames", "metrics", "deviations", "recent_history"],
        "goal": "逐帧解释动作节点和观察重点。",
    },
}

DEFAULT_SKILL = "technique_diagnosis"

STRUCTURED_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["skill", "summary", "keyPoints", "actions", "evidence", "caution", "confidence"],
    "properties": {
        "skill": {"type": "string"},
        "summary": {"type": "string"},
        "keyPoints": {"type": "array", "items": {"type": "string"}},
        "actions": {"type": "array", "items": {"type": "string"}},
        "evidence": {"type": "array", "items": {"type": "string"}},
        "caution": {"type": "string"},
        "confidence": {"type": "string"},
    },
}


def answer_question(task_result: dict[str, Any], question: str, segment_id: str | None, history: list[dict[str, str]] | None = None) -> dict[str, Any]:
    history = history or []
    segment = _find_segment(task_result, segment_id)
    skill = _route_skill(question)
    tool_whitelist = _skill_tool_whitelist(skill)
    prompt_context = _build_skill_context(task_result, segment, history, skill)
    provider_error = None

    provider, api_key = _resolve_provider()
    if provider and api_key:
        try:
            raw_answer = _ask_with_provider(provider, api_key, question, prompt_context, history, skill)
            structured = _parse_structured_answer(raw_answer, skill)
            answer = _render_structured_answer(structured)
            return {
                "answer": answer,
                "source": provider,
                "references": _build_references(segment),
                "attemptedSource": provider,
                "providerError": None,
                "skill": skill,
                "toolWhitelist": tool_whitelist,
                "structured": structured,
            }
        except Exception as exc:
            provider_error = _format_exception_chain(exc)
            print(f"[coach] provider={provider} fallback to local: {provider_error}")

    local_answer = _answer_locally(task_result, question, segment, history)
    structured = _build_local_structured_answer(local_answer, segment, skill)
    return {
        "answer": local_answer,
        "source": "local",
        "references": _build_references(segment),
        "attemptedSource": provider,
        "providerError": provider_error,
        "skill": skill,
        "toolWhitelist": tool_whitelist,
        "structured": structured,
    }


def _format_exception_chain(exc: BaseException) -> str:
    parts = []
    current: BaseException | None = exc
    seen: set[int] = set()
    while current and id(current) not in seen:
        seen.add(id(current))
        message = str(current).strip()
        label = type(current).__name__
        parts.append(f"{label}: {message}" if message else label)
        current = current.__cause__ or current.__context__
    return " <- ".join(parts)


def _summarize_http_error(label: str, exc: urllib.error.HTTPError) -> str:
    try:
        detail = exc.read().decode("utf-8", errors="replace").strip()
    except Exception:
        detail = ""
    detail = " ".join(detail.split())
    if detail:
        detail = detail[:280] + ("..." if len(detail) > 280 else "")
        return f"{label} HTTP {exc.code}: {detail}"
    return f"{label} HTTP {exc.code}"


def _find_segment(task_result: dict[str, Any], segment_id: str | None) -> dict[str, Any] | None:
    segments = task_result.get("analysis", {}).get("segments", [])
    if not segments:
        return None
    if segment_id:
        for segment in segments:
            if segment.get("id") == segment_id:
                return segment
    return segments[0]


def _build_context(task_result: dict[str, Any], segment: dict[str, Any] | None) -> dict[str, Any]:
    analysis = task_result.get("analysis", {})
    payload = {
        "overview": analysis.get("overview", {}),
        "segments": analysis.get("segments", []),
        "poseSource": task_result.get("metadata", {}).get("poseSource"),
    }
    if segment:
        payload["selectedSegment"] = segment
    return payload


def _route_skill(question: str) -> str:
    normalized = question.strip().lower()
    if not normalized or _looks_like_acknowledgement(question):
        return DEFAULT_SKILL
    for skill in ("training_plan", "risk_alert", "frame_explainer", "technique_diagnosis"):
        config = SKILL_CONFIGS.get(skill, {})
        for keyword in config.get("keywords", []):
            if keyword in normalized:
                return skill
    return DEFAULT_SKILL


def _skill_tool_whitelist(skill: str) -> list[str]:
    return list(SKILL_CONFIGS.get(skill, {}).get("tools", []))


def _build_skill_context(
    task_result: dict[str, Any],
    segment: dict[str, Any] | None,
    history: list[dict[str, str]],
    skill: str,
) -> dict[str, Any]:
    all_tools = {
        "overview": _tool_overview(task_result),
        "selected_segment": _tool_selected_segment(segment),
        "metrics": _tool_segment_metrics(segment),
        "deviations": _tool_segment_deviations(segment),
        "risks": _tool_segment_risks(segment),
        "suggestions": _tool_segment_suggestions(segment),
        "key_frames": _tool_key_frames(segment),
        "recent_history": _tool_recent_history(history),
    }
    whitelist = _skill_tool_whitelist(skill)
    selected_tools = {name: all_tools.get(name) for name in whitelist if name in all_tools}
    return {
        "skill": skill,
        "skillGoal": SKILL_CONFIGS.get(skill, {}).get("goal", ""),
        "toolWhitelist": whitelist,
        "tools": selected_tools,
    }


def _tool_overview(task_result: dict[str, Any]) -> dict[str, Any]:
    analysis = task_result.get("analysis", {})
    overview = analysis.get("overview", {})
    segments = analysis.get("segments", [])
    return {
        "summary": overview.get("summary", ""),
        "dominantSide": overview.get("dominantSide", ""),
        "poseMode": overview.get("poseMode", ""),
        "poseSource": task_result.get("metadata", {}).get("poseSource", ""),
        "segmentCount": len(segments),
    }


def _tool_selected_segment(segment: dict[str, Any] | None) -> dict[str, Any]:
    if not segment:
        return {}
    return {
        "id": segment.get("id", ""),
        "label": segment.get("label", ""),
        "confidenceText": segment.get("confidenceText", ""),
        "startTime": segment.get("startTime"),
        "endTime": segment.get("endTime"),
        "startFrame": segment.get("startFrame"),
        "endFrame": segment.get("endFrame"),
    }


def _tool_segment_metrics(segment: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not segment:
        return []
    metrics = []
    for item in segment.get("metrics", [])[:6]:
        if not isinstance(item, dict):
            continue
        metrics.append(
            {
                "label": item.get("label", ""),
                "value": item.get("value", ""),
                "status": item.get("status", ""),
            }
        )
    return metrics


def _tool_segment_deviations(segment: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not segment:
        return []
    items = []
    for item in segment.get("deviations", [])[:4]:
        if not isinstance(item, dict):
            continue
        items.append(
            {
                "title": item.get("title", ""),
                "detail": item.get("detail", ""),
                "impact": item.get("impact", ""),
            }
        )
    return items


def _tool_segment_risks(segment: dict[str, Any] | None) -> list[str]:
    if not segment:
        return []
    return [str(item) for item in segment.get("risks", [])[:4] if str(item).strip()]


def _tool_segment_suggestions(segment: dict[str, Any] | None) -> list[str]:
    if not segment:
        return []
    return [str(item) for item in segment.get("suggestions", [])[:4] if str(item).strip()]


def _tool_key_frames(segment: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not segment:
        return []
    frames = []
    for frame in segment.get("keyFrames", [])[:4]:
        if not isinstance(frame, dict):
            continue
        frames.append(
            {
                "label": frame.get("label", ""),
                "frameIndex": frame.get("frameIndex"),
                "note": frame.get("note", ""),
            }
        )
    return frames


def _tool_recent_history(history: list[dict[str, str]]) -> list[dict[str, str]]:
    items = []
    for message in history[-4:]:
        role = str(message.get("role", "user"))
        content = str(message.get("content", "")).strip()
        if not content:
            continue
        items.append({"role": role, "content": content})
    return items


def _resolve_provider() -> tuple[str | None, str | None]:
    configured = COACH_PROVIDER or "auto"
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    kimi_key = os.getenv("KIMI_API_KEY", "").strip() or os.getenv("MOONSHOT_API_KEY", "").strip()

    if configured in {"local", "none", "off", "disabled"}:
        return None, None
    if configured in {"openai", "codex"}:
        return ("openai", openai_key) if openai_key else (None, None)
    if configured in {"kimi", "moonshot"}:
        api_key = kimi_key or openai_key
        return ("kimi", api_key) if api_key else (None, None)
    if openai_key:
        return "openai", openai_key
    if kimi_key:
        return "kimi", kimi_key
    return None, None


def _build_messages(question: str, context: dict[str, Any], history: list[dict[str, str]], skill: str) -> list[dict[str, str]]:
    instructions = (
        "You are a badminton performance coach with a strict skill router contract. "
        "Use only the supplied skill context and tool payloads. "
        "Answer in Chinese and return only a valid JSON object with no markdown wrapper. "
        "The response must strictly follow this schema:\n"
        + json.dumps(STRUCTURED_RESPONSE_SCHEMA, ensure_ascii=False)
        + "\nIf evidence is limited, explicitly state uncertainty in caution."
    )
    messages = [{"role": "system", "content": instructions}]
    for item in history[-6:]:
        role = item.get("role", "user")
        if role not in {"system", "user", "assistant"}:
            role = "user"
        content = str(item.get("content", "")).strip()
        if content:
            messages.append({"role": role, "content": content})
    messages.append(
        {
            "role": "user",
            "content": (
                f"当前 skill: {skill}\n"
                + "skill上下文与工具结果:\n"
                + json.dumps(context, ensure_ascii=False, indent=2)
                + "\n\n用户问题:\n"
                + question
            ),
        }
    )
    return messages


def _resolve_api_endpoint(base_or_endpoint: str, path: str) -> str:
    normalized = base_or_endpoint.rstrip("/")
    suffix = "/" + path.strip("/")
    if normalized.endswith(suffix):
        return normalized
    return normalized + suffix


def _ask_with_provider(
    provider: str,
    api_key: str,
    question: str,
    context: dict[str, Any],
    history: list[dict[str, str]],
    skill: str,
) -> str:
    messages = _build_messages(question, context, history, skill)
    if provider == "kimi":
        return _ask_kimi(api_key, messages)
    return _ask_openai(api_key, messages)


def _parse_structured_answer(raw_text: str, skill: str) -> dict[str, Any]:
    payload = _extract_json_payload(raw_text)
    if not isinstance(payload, dict):
        raise ValueError("Model response is not a JSON object")

    summary = str(payload.get("summary", "")).strip()
    if not summary:
        raise ValueError("Structured response missing summary")

    parsed = {
        "skill": str(payload.get("skill", "")).strip() or skill,
        "summary": summary,
        "keyPoints": _normalize_string_list(payload.get("keyPoints"), limit=4),
        "actions": _normalize_string_list(payload.get("actions"), limit=4),
        "evidence": _normalize_string_list(payload.get("evidence"), limit=4),
        "caution": str(payload.get("caution", "")).strip() or "当前证据有限，请结合训练视频继续确认。",
        "confidence": str(payload.get("confidence", "")).strip() or "中等",
    }
    if not parsed["actions"]:
        parsed["actions"] = ["先按当前片段做慢速分解复盘，再逐步恢复正常节奏。"]
    return parsed


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty model response")
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except Exception:
        pass

    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        try:
            data = json.loads(fenced.group(1))
            if isinstance(data, dict):
                return data
        except Exception:
            pass

    left = text.find("{")
    right = text.rfind("}")
    if left == -1 or right <= left:
        raise ValueError("No JSON object found in model response")
    data = json.loads(text[left : right + 1])
    if not isinstance(data, dict):
        raise ValueError("JSON payload is not an object")
    return data


def _normalize_string_list(value: Any, limit: int = 4) -> list[str]:
    if not isinstance(value, list):
        return []
    items: list[str] = []
    for item in value:
        text = str(item).strip()
        if not text:
            continue
        items.append(text)
        if len(items) >= limit:
            break
    return items


def _render_structured_answer(structured: dict[str, Any]) -> str:
    lines = [structured.get("summary", "").strip()]
    key_points = structured.get("keyPoints", []) or []
    actions = structured.get("actions", []) or []
    evidence = structured.get("evidence", []) or []
    caution = structured.get("caution", "").strip()
    confidence = structured.get("confidence", "").strip()

    if key_points:
        lines.append("关键点：" + "；".join(key_points))
    if actions:
        lines.append("建议步骤：")
        for index, action in enumerate(actions, start=1):
            lines.append(f"{index}. {action}")
    if evidence:
        lines.append("证据：" + "；".join(evidence))
    if caution:
        lines.append("风险提醒：" + caution)
    if confidence:
        lines.append("判断置信度：" + confidence)
    return "\n".join(line for line in lines if line)


def _build_local_structured_answer(local_answer: str, segment: dict[str, Any] | None, skill: str) -> dict[str, Any]:
    lines = [line.strip() for line in local_answer.splitlines() if line.strip()]
    summary = lines[0] if lines else local_answer[:120]
    metrics = segment.get("metrics", []) if segment else []
    deviations = segment.get("deviations", []) if segment else []
    suggestions = segment.get("suggestions", []) if segment else []
    risks = segment.get("risks", []) if segment else []
    evidence = [f"{item.get('label', '指标')}: {item.get('value', '-')}" for item in metrics[:3] if isinstance(item, dict)]
    key_points = [str(item.get("title", "")).strip() for item in deviations[:3] if isinstance(item, dict) and str(item.get("title", "")).strip()]
    actions = [str(item).strip() for item in suggestions[:3] if str(item).strip()]
    caution = str(risks[0]).strip() if risks else "当前回答来自本地规则，建议结合视频逐帧确认。"
    confidence = str(segment.get("confidenceText", "中等")).strip() if segment else "中等"
    return {
        "skill": skill,
        "summary": summary or "当前片段已完成基础分析。",
        "keyPoints": key_points,
        "actions": actions or ["先按建议动作做慢速分解练习，再回看关键帧。"],
        "evidence": evidence,
        "caution": caution,
        "confidence": confidence,
    }


def _build_responses_input(messages: list[dict[str, str]]) -> list[dict[str, Any]]:
    payload = []
    for message in messages:
        payload.append(
            {
                "role": message["role"],
                "content": [{"type": "input_text", "text": message["content"]}],
            }
        )
    return payload


def _strip_reasoning_markup(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    return cleaned or text.strip()


def _extract_message_text(content: Any) -> str | None:
    if isinstance(content, str) and content.strip():
        return _strip_reasoning_markup(content)
    if isinstance(content, list):
        texts = []
        for item in content:
            if isinstance(item, str):
                texts.append(item)
                continue
            if isinstance(item, dict):
                text = item.get("text") or item.get("content") or ""
                if text:
                    texts.append(text)
        if texts:
            return _strip_reasoning_markup("\n".join(texts))
    return None


def _is_official_openai_base(base_url: str) -> bool:
    return "api.openai.com" in base_url.strip().lower()


def _ask_openai(api_key: str, messages: list[dict[str, str]]) -> str:
    model = os.getenv("OPENAI_MODEL", OPENAI_DEFAULT_MODEL)
    if not _is_official_openai_base(OPENAI_API_BASE):
        body = json.dumps(
            {
                "model": model,
                "messages": messages,
                "temperature": 0.6,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        request = urllib.request.Request(
            _resolve_api_endpoint(OPENAI_API_BASE, "chat/completions"),
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(_summarize_http_error("OpenAI-compatible", exc)) from exc
        except urllib.error.URLError as exc:
            reason = getattr(exc, "reason", exc)
            raise RuntimeError(f"OpenAI-compatible request failed: {reason}") from exc

        choices = payload.get("choices", [])
        if not choices:
            raise RuntimeError("No choice returned from OpenAI-compatible gateway")
        message = choices[0].get("message", {})
        text = _extract_message_text(message.get("content", ""))
        if text:
            return text
        raise RuntimeError("No message returned from OpenAI-compatible gateway")

    body = json.dumps({"model": model, "input": _build_responses_input(messages)}, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        _resolve_api_endpoint(OPENAI_API_BASE, "responses"),
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(_summarize_http_error("OpenAI", exc)) from exc
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", exc)
        raise RuntimeError(f"OpenAI request failed: {reason}") from exc

    for item in payload.get("output", []):
        if item.get("type") != "message":
            continue
        texts = []
        for part in item.get("content", []):
            if part.get("type") in {"output_text", "text"}:
                texts.append(part.get("text", ""))
        if texts:
            return "\n".join(texts).strip()
    raise RuntimeError("No message returned from OpenAI")


def _ask_kimi(api_key: str, messages: list[dict[str, str]]) -> str:
    model = os.getenv("KIMI_MODEL", "").strip() or os.getenv("MOONSHOT_MODEL", "").strip() or KIMI_DEFAULT_MODEL
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": 0.6,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    request = urllib.request.Request(
        _resolve_api_endpoint(KIMI_API_BASE, "chat/completions"),
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(_summarize_http_error("Kimi", exc)) from exc
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", exc)
        raise RuntimeError(f"Kimi request failed: {reason}") from exc

    choices = payload.get("choices", [])
    if not choices:
        raise RuntimeError("No choice returned from Kimi")
    message = choices[0].get("message", {})
    text = _extract_message_text(message.get("content", ""))
    if text:
        return text
    raise RuntimeError("No message returned from Kimi")


def _answer_locally(task_result: dict[str, Any], question: str, segment: dict[str, Any] | None, history: list[dict[str, str]] | None = None) -> str:
    history = history or []
    analysis = task_result.get("analysis", {})
    overview = analysis.get("overview", {})
    if not segment:
        return (
            f"{overview.get('summary', '当前还没有可引用的动作片段。')}\n\n"
            "当前没有定位到明确片段，建议上传包含准备、击球、还原三段的训练视频。"
        )

    raw_question = question.strip()
    normalized_question = _expand_followup_question(raw_question, history)
    lower_question = normalized_question.lower()

    label = segment.get("label", "动作")
    confidence = segment.get("confidenceText", "中等")
    deviations = segment.get("deviations", [])
    suggestions = segment.get("suggestions", [])
    risks = segment.get("risks", [])
    metrics = segment.get("metrics", [])
    key_frames = segment.get("keyFrames", [])

    lead_issue = deviations[0] if deviations else {}
    secondary_issue = deviations[1] if len(deviations) > 1 else None
    issue_title = lead_issue.get("title", "动作节奏和击球点")
    issue_detail = lead_issue.get("detail", "当前片段更适合先把准备、击球、还原三段拆开看。")
    issue_impact = lead_issue.get("impact", _join_texts(risks[:2], "；")) or "连续回合里的稳定性会先受影响。"
    if issue_title == "整体节奏基本完整":
        issue_title = "击球点和重心回收"
        issue_detail = "当前大框架已经连上，下一步更值得细抠的是击球点稳定性和还原速度。"
        issue_impact = "连续多拍时的稳定性、二次启动和落点控制都会先受影响。"
    lead_suggestion = suggestions[0] if suggestions else "先把准备、击球、还原三段连续录全，再做局部微调。"
    warning_metrics = [item for item in metrics if item.get("status") == "warning"] or metrics[:3]
    keyframe_map = {frame.get("label", ""): frame for frame in key_frames}

    if _looks_like_acknowledgement(raw_question):
        lines = [f"那我继续往下拆“{label}”这段动作。"]
        lines.append(f"你这段当前最值得继续盯的是“{issue_title}”：{issue_detail}")
        impact_frame = keyframe_map.get("击球")
        recovery_frame = keyframe_map.get("还原")
        if impact_frame:
            lines.append(f"先看击球帧 F{impact_frame.get('frameIndex')}，确认拍点是不是还留在舒服、稳定的发力位置。")
        if recovery_frame:
            lines.append(f"再看还原帧 F{recovery_frame.get('frameIndex')}，确认重心有没有及时回到双脚中线附近。")
        lines.append("如果你想继续像真人教练一样往下聊，下一句可以直接问我：准备段怎么改、给我一个 10 分钟训练方案、或者这段为什么风险最大。")
        return "\n".join(lines)

    if _contains_any(lower_question, ["为什么", "判定", "依据", "证据", "判断", "识别", "why"]):
        lines = [
            f"系统将这段判为“{label}”，当前置信度为 {confidence}。",
            ACTION_REASON_MAP.get(label, "这个判定来自击球高度、挥拍速度、步伐和重心指标的综合评分。"),
        ]
        if warning_metrics:
            lines.append("直接证据包括：" + _join_texts([f"{item['label']}为 {item['value']}" for item in warning_metrics[:3]], "；") + "。")
        if deviations:
            lines.append("同时看到的动作偏差有：" + _join_texts([item.get("title", "") for item in deviations[:2]], "；") + "。")
        return "\n".join(lines)

    if _contains_any(lower_question, ["先练", "优先", "重点", "先改", "先做"]):
        lines = [f"如果只先练一个点，先处理“{issue_title}”。"]
        lines.append(f"原因是它最直接影响：{issue_impact}")
        lines.append(f"落地做法：{lead_suggestion}")
        impact_frame = keyframe_map.get("击球") or keyframe_map.get("还原")
        if impact_frame:
            lines.append(f"回看时优先盯 F{impact_frame.get('frameIndex')}，先确认这个节点有没有改善。")
        return "\n".join(lines)

    if _contains_any(lower_question, ["风险", "受伤", "代偿", "危险", "伤病"]):
        lines = [f"这段动作的主要风险是：{_ensure_sentence(_join_texts(risks[:2], '；') or issue_impact)}"]
        lines.append(f"为了先把风险降下来，建议先做：{lead_suggestion}")
        if secondary_issue:
            lines.append(f"第二个需要顺带盯住的点是“{secondary_issue.get('title', '节奏连贯性')}”。")
        return "\n".join(lines)

    if _contains_any(lower_question, ["指标", "数据", "数值", "速度", "高度", "伸展", "支撑", "膝", "重心偏移"]):
        lines = [f"这段“{label}”最值得看的数据有："]
        for index, item in enumerate(warning_metrics[:4], start=1):
            state_text = "处于建议区间" if item.get("status") == "good" else "需要重点关注" if item.get("status") == "warning" else "作为参考值"
            lines.append(f"{index}. {item.get('label', '指标')}：{item.get('value', '-')}（{state_text}）")
        lines.append(f"这些数据落回动作本身，核心问题是：{issue_detail}")
        return "\n".join(lines)

    if _contains_any(lower_question, ["步伐", "重心"]):
        lines = [
            _join_texts(risks[:2], "；") or "这段最主要的问题来自支撑面和重心回收。",
            f"优先动作：{lead_suggestion}",
        ]
        recovery_frame = keyframe_map.get("还原")
        if recovery_frame:
            lines.append(f"重点看还原帧 F{recovery_frame.get('frameIndex')}，确认髋部有没有回到双脚中线附近。")
        return "\n".join(lines)

    if _contains_any(lower_question, ["哪一帧", "关键帧", "哪个阶段", "看哪里", "准备", "击球", "还原"]):
        lines = ["建议先按这三个节点看："]
        ordered_frames = [keyframe_map.get("准备"), keyframe_map.get("击球"), keyframe_map.get("还原")]
        ordered_frames = [frame for frame in ordered_frames if frame]
        for index, frame in enumerate(ordered_frames, start=1):
            lines.append(f"{index}. {frame.get('label')}帧 F{frame.get('frameIndex')}：{frame.get('note')}")
        lines.append(f"当前最值得盯住的是“{issue_title}”，看它是从哪个节点开始出现的。")
        return "\n".join(lines)

    if _contains_any(lower_question, ["纠正", "对比", "轨迹", "coach-guided", "差在哪", "差别"]):
        lines = ["纠正轨迹不是重建真实人体，而是把关键关节往更合理的技术模板方向推近。"]
        lines.append(f"你当前和建议动作最主要的差异是“{issue_title}”。")
        lines.append(issue_detail)
        lines.append(f"回看对比时，先盯这一条口令：{lead_suggestion}")
        return "\n".join(lines)

    if _contains_any(lower_question, ["练习", "训练", "组数", "频次", "多久", "每天", "怎么练"]):
        lines = ["建议先把训练拆成单一目标，而不是一次想改完所有点。"]
        lines.append(f"这段先练：{ACTION_DRILL_MAP.get(label, '围绕一个问题做固定节奏重复。')}")
        lines.append(f"每组只盯一个口令：{lead_suggestion}")
        impact_frame = keyframe_map.get("击球") or keyframe_map.get("准备")
        if impact_frame:
            lines.append(f"每做完一组就回看 F{impact_frame.get('frameIndex')}，确认这个关键节点是否更稳定。")
        return "\n".join(lines)

    if _contains_any(lower_question, ["怎么改", "如何", "改", "提高", "优化", "调整"]):
        lines = [f"针对“{label}”这个片段，优先按下面顺序调整："]
        if suggestions:
            for index, item in enumerate(suggestions[:3], start=1):
                lines.append(f"{index}. {item}")
        else:
            lines.append("1. 先把准备、击球、还原三段动作连贯录全，再细修局部动作。")
        lines.append(f"当前最主要的问题是：{issue_detail}")
        return "\n".join(lines)

    lines = [f"当前片段主动作是“{label}”，置信度为 {confidence}。"]
    if deviations:
        lines.append("最关键的两个问题是：" + _join_texts([item.get("title", "") for item in deviations[:2]], "；") + "。")
    if suggestions:
        lines.append("建议先执行：" + _join_texts(suggestions[:2], "；") + "。")
    else:
        lines.append("建议先把准备、击球、还原三段录完整，再继续细修局部动作。")
    lines.append("如果你想继续深挖，下一句可以直接问我：为什么这么判、先练什么、还是给一套训练方案。")
    return "\n".join(lines)


def _looks_like_acknowledgement(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if stripped in ACKNOWLEDGEMENT_WORDS:
        return True
    return len(stripped) <= 6 and stripped.endswith(("嗯", "哈", "呢", "呀"))


def _expand_followup_question(question: str, history: list[dict[str, str]]) -> str:
    text = question.strip()
    if not text or not history or _looks_like_acknowledgement(text):
        return text
    if len(text) > 8 and not _contains_any(text, ["然后", "继续", "那", "详细", "展开"]):
        return text
    last_user_question = ""
    for item in reversed(history):
        if item.get("role") == "user" and item.get("content"):
            last_user_question = item["content"].strip()
            break
    if not last_user_question:
        return text
    return f"{last_user_question}。补充追问：{text}"


def _contains_any(text: str, keywords: list[str]) -> bool:
    return any(keyword in text for keyword in keywords)


def _join_texts(items: list[str], separator: str) -> str:
    return separator.join(item for item in items if item)


def _ensure_sentence(text: str) -> str:
    return text if text.endswith(("。", "！", "？")) else text + "。"


def _build_references(segment: dict[str, Any] | None) -> list[str]:
    if not segment:
        return []
    refs = [segment.get("label", "动作片段")]
    for frame in segment.get("keyFrames", [])[:3]:
        refs.append(f"{frame.get('label')}@F{frame.get('frameIndex')}")
    return refs


