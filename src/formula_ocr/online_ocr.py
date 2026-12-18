"""在线高精度公式识别模块（兼容 OpenAI Vision Chat Completions 接口）。"""

from __future__ import annotations

import base64
import io
import json
import re
import time
from dataclasses import dataclass
from typing import Literal

import requests
from PIL import Image

from .ocr_engine import (
    ProgressCallback,
    RecognizeResult,
    post_process_latex,
    preprocess_formula_image,
)

OnlineErrorCategory = Literal[
    "config",
    "auth",
    "quota",
    "permission",
    "not_found",
    "rate_limit",
    "timeout",
    "network",
    "server",
    "response",
]


@dataclass(frozen=True)
class ApiProviderPreset:
    id: str
    label: str
    base_url: str
    default_model: str


# 常见 OpenAI 视觉兼容服务商预设（DeepSeek deepseek-flash 作为首选默认）
ONLINE_API_PRESETS: tuple[ApiProviderPreset, ...] = (
    ApiProviderPreset(
        id="deepseek",
        label="DeepSeek（推荐首选）",
        base_url="https://api.deepseek.com",
        default_model="deepseek-flash",
    ),
    ApiProviderPreset(
        id="dashscope",
        label="阿里云百炼（通义千问）",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        default_model="qwen-vl-max-latest",
    ),
    ApiProviderPreset(
        id="bigmodel",
        label="智谱 BigModel",
        base_url="https://open.bigmodel.cn/api/paas/v4",
        default_model="glm-4v-flash",
    ),
    ApiProviderPreset(
        id="siliconflow",
        label="硅基流动 SiliconFlow",
        base_url="https://api.siliconflow.cn/v1",
        default_model="Qwen/Qwen2.5-VL-72B-Instruct",
    ),
    ApiProviderPreset(
        id="openai",
        label="OpenAI 官方",
        base_url="https://api.openai.com/v1",
        default_model="gpt-4o-mini",
    ),
    ApiProviderPreset(
        id="openrouter",
        label="OpenRouter",
        base_url="https://openrouter.ai/api/v1",
        default_model="openai/gpt-4o-mini",
    ),
    ApiProviderPreset(
        id="custom",
        label="自定义 OpenAI 兼容接口",
        base_url="",
        default_model="",
    ),
)


class OnlineOCRError(RuntimeError):
    """结构化在线识别错误，提供面向用户的明确中文故障原因与原始技术细节。"""

    def __init__(
        self,
        category: OnlineErrorCategory,
        user_message: str,
        detail: str = "",
        status_code: int | None = None,
    ) -> None:
        self.category = category
        self.user_message = user_message
        self.detail = detail
        self.status_code = status_code
        super().__init__(user_message)


def detect_preset_id(base_url: str) -> str:
    """根据当前 Base URL 匹配对应的服务商预设 ID，未匹配则返回 'custom'。"""
    clean = (base_url or "").strip().rstrip("/").lower()
    if not clean:
        return "custom"
    for preset in ONLINE_API_PRESETS:
        if preset.base_url and clean == preset.base_url.rstrip("/").lower():
            return preset.id
    if "deepseek.com" in clean:
        return "deepseek"
    if "dashscope.aliyuncs.com" in clean:
        return "dashscope"
    if "bigmodel.cn" in clean:
        return "bigmodel"
    if "siliconflow" in clean:
        return "siliconflow"
    if "openai.com" in clean:
        return "openai"
    if "openrouter.ai" in clean:
        return "openrouter"
    return "custom"


def _extract_error_message(body_text: str) -> str:
    raw = (body_text or "").strip()
    if not raw:
        return ""
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            err = parsed.get("error")
            if isinstance(err, dict):
                parts = [
                    str(err.get("code") or "").strip(),
                    str(err.get("message") or "").strip(),
                ]
                msg = " - ".join(p for p in parts if p)
                if msg:
                    return msg[:220]
            msg = str(parsed.get("message") or parsed.get("detail") or "").strip()
            if msg:
                return msg[:220]
    except Exception:
        pass
    return raw[:220]


def classify_http_error(status_code: int, body_text: str, reason: str = "") -> OnlineOCRError:
    """将 HTTP 状态码和接口报错体映射为清晰的中文诊断建议。"""
    detail = _extract_error_message(body_text) or reason or f"HTTP {status_code}"
    low = detail.lower()

    quota_tokens = (
        "insufficient_balance",
        "insufficient_quota",
        "insufficient balance",
        "insufficient quota",
        "balance",
        "arrears",
        "overdue",
        "billing",
        "credit",
        "余额不足",
        "欠费",
        "额度不足",
    )
    if status_code == 402 or any(tok in low for tok in quota_tokens):
        return OnlineOCRError(
            "quota",
            "API 账户余额不足或已欠费，请前往服务商后台充值后再使用在线模式。",
            detail=detail,
            status_code=status_code,
        )

    if status_code == 401 or any(
        tok in low for tok in ("invalid_api_key", "incorrect api key", "unauthorized", "authentication")
    ):
        return OnlineOCRError(
            "auth",
            "API Key 无效或格式有误，请在「设置」中重新检查 API Key。",
            detail=detail,
            status_code=status_code,
        )

    if status_code == 403:
        return OnlineOCRError(
            "permission",
            "无权访问该模型或接口（HTTP 403），请确认账号权限或模型已开通。",
            detail=detail,
            status_code=status_code,
        )

    if status_code == 404 or any(
        tok in low for tok in ("model_not_found", "does not exist", "not found", "invalid model")
    ):
        return OnlineOCRError(
            "not_found",
            "模型名称或 API Base URL 不正确（HTTP 404），请在「设置」中核对地址或点击「自动获取」。",
            detail=detail,
            status_code=status_code,
        )

    if status_code == 429 or "rate_limit" in low or "rate limit" in low:
        return OnlineOCRError(
            "rate_limit",
            "API 请求频率超限或当前配额受限（HTTP 429），请稍后再试。",
            detail=detail,
            status_code=status_code,
        )

    if status_code >= 500:
        return OnlineOCRError(
            "server",
            f"API 服务商暂时异常（HTTP {status_code}），请稍后重试。",
            detail=detail,
            status_code=status_code,
        )

    return OnlineOCRError(
        "response",
        f"在线接口返回错误（HTTP {status_code}）：{detail}",
        detail=detail,
        status_code=status_code,
    )


def classify_request_exception(exc: Exception, timeout: int) -> OnlineOCRError:
    """将 requests 网络/超时异常转换为易懂的中文提示。"""
    if isinstance(exc, OnlineOCRError):
        return exc
    if isinstance(exc, requests.Timeout):
        return OnlineOCRError(
            "timeout",
            f"在线接口请求超时（当前超时 {timeout} 秒），请检查网络/代理或在「设置」中调大超时时间。",
            detail=str(exc),
        )
    if isinstance(exc, requests.exceptions.SSLError):
        return OnlineOCRError(
            "network",
            "HTTPS 证书校验失败，请检查代理软件或 API Base URL 是否正确。",
            detail=str(exc),
        )
    if isinstance(exc, requests.exceptions.ConnectionError):
        return OnlineOCRError(
            "network",
            "无法连接到 API 服务器，请检查网络连接、代理或 API Base URL。",
            detail=str(exc),
        )
    return OnlineOCRError("network", f"在线请求异常：{exc}", detail=str(exc))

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
    if "openrouter.ai" in low:
        return "openai/gpt-4o-mini"
    if "generativelanguage.googleapis.com" in low:
        return "gemini-2.5-flash"
    return ""


def test_online_connection(
    base_url: str,
    api_key: str,
    model: str = "",
    timeout: int = 15,
) -> str:
    """发起一次极简校验请求，同时验证 Key、余额、模型名称与网络延迟。"""
    clean_url = (base_url or "").strip().rstrip("/")
    clean_key = (api_key or "").strip()
    if not clean_url or not clean_key:
        raise OnlineOCRError("config", "请先填写 API Base URL 和 API Key。")

    target_model = (model or "").strip() or infer_default_model(clean_url)
    if not target_model:
        models = fetch_available_models(clean_url, clean_key, timeout=min(timeout, 12))
        target_model = models[0]

    endpoint = (
        clean_url
        if clean_url.endswith("/chat/completions")
        else f"{clean_url}/chat/completions"
    )
    payload = {
        "model": target_model,
        "max_tokens": 1,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "1"}],
    }
    headers = {
        "Authorization": f"Bearer {clean_key}",
        "Content-Type": "application/json",
    }

    t0 = time.perf_counter()
    try:
        resp = requests.post(endpoint, headers=headers, json=payload, timeout=timeout)
    except Exception as exc:
        raise classify_request_exception(exc, timeout) from exc

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    if resp.status_code != 200:
        raise classify_http_error(resp.status_code, resp.text, resp.reason)

    return f"连接成功！模型 {target_model} 可正常调用（响应 {elapsed_ms} ms）"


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
                last_err = classify_http_error(resp.status_code, resp.text, resp.reason).user_message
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
            last_err = classify_request_exception(exc, timeout).user_message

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
        try:
            resp = requests.post(
                self._build_endpoint(),
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
        except Exception as exc:
            raise classify_request_exception(exc, self.timeout) from exc
        elapsed_ms = int(round((time.perf_counter() - t0) * 1000))

        if resp.status_code != 200:
            raise classify_http_error(resp.status_code, resp.text, resp.reason)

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
