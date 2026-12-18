"""在线高精度公式识别模块（兼容 OpenAI Vision Chat Completions 接口）。"""

from __future__ import annotations

import base64
import io
import re
import time

import requests
from PIL import Image

from .ocr_engine import (
    ProgressCallback,
    RecognizeResult,
    post_process_latex,
    preprocess_formula_image,
)

_SYSTEM_PROMPT = (
    "你是一个高精度数学公式 OCR 引擎。"
    "请将图片中的数学公式准确转换为标准 LaTeX 代码。\n"
    "要求：\n"
    "1. 只输出纯 LaTeX 公式代码，不要包含任何解释、Markdown 代码块标记（如 ```latex）或外层 $/$$ 定界符。\n"
    "2. 请结合数学上下文区分相似字符（例如积分变量为 d\\theta 时积分上下限应为 \\theta_1,\\theta_2 而非 0_1,0_2）。\n"
    "3. 导数撇号统一使用标准半角单引号 ' 或 ''，不要使用全角引号或嵌套上标 ^{'^{\\prime}}。\n"
    "4. 空格不要使用 ~，请使用标准 LaTeX 空格 \\, 或 \\ 。\n"
    "5. 除非图片中明确是向量/矩阵粗体符号，否则不要对普通字母滥用 \\mathbf 或 \\bf。\n"
    "6. 英文多字母词或下标（如 mean HF、HF）请使用 \\mathrm{...}（词间空格用 \\ ），不要使用 \\text{...}；仅含中文文字时才用 \\text{...}。"
)

# 视觉/多模态模型关键词优先级（分值越高越优先推荐）
_VISION_KEYWORDS: tuple[tuple[str, int], ...] = (
    ("deepseek-flash", 100),
    ("vision", 90),
    ("-vl", 88),
    ("vl-", 88),
    ("4v", 85),
    ("4o", 82),
    ("ocr", 80),
    ("flash", 75),
    ("gemini", 70),
    ("claude-3", 65),
    ("claude-4", 65),
    ("pixtral", 60),
    ("internvl", 60),
)


def _strip_code_fences(text: str) -> str:
    """移除模型偶尔附带的 Markdown 代码块标记或前后说明。"""
    cleaned = (text or "").strip()
    fence = re.search(
        r"```(?:latex|tex|math)?\s*\n?(.*?)```",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fence:
        cleaned = fence.group(1).strip()
    return cleaned


def _vision_priority(model_id: str) -> tuple[int, str]:
    low = model_id.lower()
    score = 0
    for kw, weight in _VISION_KEYWORDS:
        if kw in low:
            score = max(score, weight)
    return (-score, low)


def rank_vision_models(model_ids: list[str]) -> list[str]:
    """去重并将支持视觉/多模态的模型排到列表最前。"""
    unique = list(dict.fromkeys(m.strip() for m in model_ids if m and m.strip()))
    return sorted(unique, key=_vision_priority)


def infer_default_model(base_url: str) -> str:
    """根据常见服务商 Base URL 推断默认视觉模型名。"""
    low = (base_url or "").strip().lower()
    if "deepseek.com" in low:
        return "deepseek-flash"
    if "dashscope.aliyuncs.com" in low:
        return "qwen-vl-max-latest"
    if "bigmodel.cn" in low:
        return "glm-4v-flash"
    if "siliconflow" in low:
        return "Qwen/Qwen2.5-VL-72B-Instruct"
    if "openai.com" in low:
        return "gpt-4o-mini"
    if "generativelanguage.googleapis.com" in low:
        return "gemini-2.5-flash"
    return ""


def _build_models_endpoints(base_url: str) -> list[str]:
    clean = base_url.strip().rstrip("/")
    if clean.endswith("/chat/completions"):
        clean = clean[: -len("/chat/completions")]
    if clean.endswith("/models"):
        return [clean]
    candidates = [f"{clean}/models"]
    if not clean.endswith("/v1") and not clean.endswith("/v4"):
        candidates.append(f"{clean}/v1/models")
    return candidates


def fetch_available_models(
    base_url: str,
    api_key: str,
    timeout: int = 12,
) -> list[str]:
    """调用 OpenAI 兼容 /models 接口拉取可用模型，并按视觉能力排序。"""
    if not base_url.strip() or not api_key.strip():
        raise ValueError("请先填写 API Base URL 和 API Key")

    headers = {"Authorization": f"Bearer {api_key.strip()}"}
    last_err = ""
    for url in _build_models_endpoints(base_url):
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            if resp.status_code != 200:
                last_err = f"HTTP {resp.status_code}: {resp.text[:160].strip() or resp.reason}"
                continue
            payload = resp.json()
            items = payload.get("data") if isinstance(payload, dict) else payload
            if isinstance(items, list):
                ids = [
                    str(item.get("id", "")).strip()
                    for item in items
                    if isinstance(item, dict) and item.get("id")
                ]
                ranked = rank_vision_models(ids)
                if ranked:
                    return ranked
            last_err = "接口返回模型列表为空"
        except Exception as exc:
            last_err = str(exc)

    raise RuntimeError(last_err or "未能获取到可用模型列表")


class OnlineFormulaOCR:
    """调用 OpenAI 兼容的视觉大模型 API 识别数学公式。"""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str = "",
        timeout: int = 25,
    ) -> None:
        self.base_url = str(base_url or "").strip().rstrip("/")
        self.api_key = str(api_key or "").strip()
        self.model = str(model or "").strip()
        try:
            self.timeout = max(5, int(timeout))
        except (TypeError, ValueError):
            self.timeout = 25

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url and self.api_key)

    def _build_endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def _resolve_model_name(self, progress_cb: ProgressCallback | None = None) -> str:
        if self.model:
            return self.model
        if progress_cb:
            progress_cb("未指定模型名称，正在自动识别可用视觉模型...")
        try:
            models = fetch_available_models(
                self.base_url, self.api_key, timeout=min(self.timeout, 10)
            )
            if models:
                self.model = models[0]
                return self.model
        except Exception:
            pass

        inferred = infer_default_model(self.base_url)
        if inferred:
            self.model = inferred
            return self.model
        raise ValueError("未能自动识别模型名称，请在设置中点击「自动获取」或手动填写视觉模型名")

    def recognize(
        self,
        image: Image.Image,
        progress_cb: ProgressCallback | None = None,
        strip_bold: bool = False,
    ) -> RecognizeResult:
        if not self.is_configured:
            raise ValueError("尚未在设置中填写 API Base URL 和 API Key")

        model_name = self._resolve_model_name(progress_cb=progress_cb)

        if progress_cb:
            progress_cb(f"正在调用在线高精度模型（{model_name}）识别...")

        processed, inverted = preprocess_formula_image(
            image, auto_invert_dark=True, trim_whitespace=True, pad=12
        )
        bio = io.BytesIO()
        processed.save(bio, format="PNG")
        b64_png = base64.b64encode(bio.getvalue()).decode("ascii")

        payload = {
            "model": model_name,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "请精准识别这张图片中的数学公式并输出纯 LaTeX 代码。",
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64_png}"},
                        },
                    ],
                },
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        t0 = time.perf_counter()
        resp = requests.post(
            self._build_endpoint(),
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        elapsed_ms = int(round((time.perf_counter() - t0) * 1000))

        if resp.status_code != 200:
            snippet = resp.text[:200].strip()
            raise RuntimeError(f"HTTP {resp.status_code}: {snippet or resp.reason}")

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("在线接口未返回有效 choices")

        first_choice = choices[0] if isinstance(choices[0], dict) else {}
        message = first_choice.get("message")
        if not isinstance(message, dict):
            raise RuntimeError("在线接口返回缺少有效的 message 对象")

        msg_content = message.get("content")
        if msg_content is None:
            refusal = str(message.get("refusal") or "").strip()
            detail = f"（{refusal}）" if refusal else ""
            raise RuntimeError(f"在线模型未返回有效公式文本{detail}")
        if isinstance(msg_content, str):
            raw_text = msg_content.strip()
        elif isinstance(msg_content, list):
            parts = [
                item["text"]
                for item in msg_content
                if isinstance(item, dict)
                and item.get("type") == "text"
                and isinstance(item.get("text"), str)
            ]
            raw_text = "\n".join(parts).strip()
        else:
            raise RuntimeError(f"在线模型返回了不支持的内容类型：{type(msg_content).__name__}")

        raw_text = _strip_code_fences(raw_text)
        cleaned = post_process_latex(raw_text, strip_bold=strip_bold)
        if not cleaned:
            raise RuntimeError("在线模型返回结果为空")

        return RecognizeResult(
            latex=cleaned,
            raw_latex=raw_text,
            device=f"online:{model_name}",
            elapsed_ms=elapsed_ms,
            inverted=inverted,
        )
