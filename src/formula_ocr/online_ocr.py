"""在线高精度公式识别模块（兼容 OpenAI Vision Chat Completions 接口）。"""

from __future__ import annotations

import base64
import io
import json
import re
import time
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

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
    recommended_models: tuple[str, ...] = ()
    protocol: Literal["openai", "anthropic"] = "openai"


REASONING_EFFORT_OPTIONS: tuple[tuple[str, str], ...] = (
    ("default", "默认（由模型自动决定）"),
    ("none", "关闭思考（速度最快）"),
    ("low", "低（轻度推理核验）"),
    ("medium", "中（复杂公式均衡）"),
    ("high", "高（深度推理纠错）"),
)

_VALID_REASONING_EFFORTS = {code for code, _ in REASONING_EFFORT_OPTIONS}
_ANTHROPIC_VERSION = "2023-06-01"

# 按综合智力梯度排序，DeepSeek 固定首位；各服务商默认均选用最新快速多模态/视觉模型
ONLINE_API_PRESETS: tuple[ApiProviderPreset, ...] = (
    ApiProviderPreset(
        id="deepseek",
        label="DeepSeek（推荐首选）",
        base_url="https://api.deepseek.com",
        default_model="deepseek-flash",
        recommended_models=("deepseek-flash", "deepseek-v4-pro"),
    ),
    ApiProviderPreset(
        id="claude",
        label="Anthropic Claude",
        base_url="https://api.anthropic.com/v1",
        default_model="claude-haiku-5-5",
        recommended_models=("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"),
        protocol="anthropic",
    ),
    ApiProviderPreset(
        id="gemini",
        label="Google Gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        default_model="gemini-3.8-flash",
        recommended_models=("gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash"),
    ),
    ApiProviderPreset(
        id="openai",
        label="OpenAI",
        base_url="https://api.openai.com/v1",
        default_model="gpt-6-luna",
        recommended_models=("gpt-6-luna", "gpt-6.1-terra", "gpt-5.4-mini"),
    ),
    ApiProviderPreset(
        id="dashscope",
        label="阿里云百炼（通义千问）",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        default_model="qwen3.8-flash",
        recommended_models=("qwen3.8-flash", "qwen3.6-flash", "qwen3-vl-plus", "qwen4-max"),
    ),
    ApiProviderPreset(
        id="kimi",
        label="月之暗面 Kimi",
        base_url="https://api.moonshot.cn/v1",
        default_model="kimi-k3.1-pro-highspeed",
        recommended_models=("kimi-k3.1-pro-highspeed", "kimi-k3.1-pro"),
    ),
    ApiProviderPreset(
        id="bigmodel",
        label="智谱 BigModel（GLM）",
        base_url="https://open.bigmodel.cn/api/paas/v4",
        default_model="glm-5.3-flash",
        recommended_models=("glm-5.3-flash", "glm-4.6v-flash"),
    ),
    ApiProviderPreset(
        id="volcengine",
        label="火山方舟（豆包）",
        base_url="https://ark.cn-beijing.volces.com/api/v3",
        default_model="doubao-seed-2-0-lite",
        recommended_models=("doubao-seed-2-0-lite", "doubao-seed-2-0-mini", "doubao-seed-1.6-flash"),
    ),
    ApiProviderPreset(
        id="hunyuan",
        label="腾讯混元（Hunyuan）",
        base_url="https://api.hunyuan.cloud.tencent.com/v1",
        default_model="hy4-flash",
        recommended_models=("hy4-flash", "hunyuan-turbos-vision", "hy4"),
    ),
    ApiProviderPreset(
        id="openrouter",
        label="OpenRouter（多模型聚合）",
        base_url="https://openrouter.ai/api/v1",
        default_model="google/gemini-3.8-flash",
        recommended_models=(
            "google/gemini-3.8-flash",
            "anthropic/claude-haiku-5-5",
            "openai/gpt-6-luna",
        ),
    ),
    ApiProviderPreset(
        id="siliconflow",
        label="硅基流动 SiliconFlow",
        base_url="https://api.siliconflow.cn/v1",
        default_model="Qwen/Qwen3-VL-32B-Instruct",
        recommended_models=("Qwen/Qwen3-VL-32B-Instruct", "Qwen/Qwen2.5-VL-72B-Instruct"),
    ),
    ApiProviderPreset(
        id="custom",
        label="自定义兼容接口",
        base_url="",
        default_model="",
        recommended_models=(),
    ),
)


def get_preset_by_id(preset_id: str) -> ApiProviderPreset | None:
    target = (preset_id or "").strip().lower()
    for preset in ONLINE_API_PRESETS:
        if preset.id == target:
            return preset
    return None


def is_anthropic_endpoint(base_url: str) -> bool:
    """判断接口是否应使用 Anthropic 原生 Messages API（/v1/messages + x-api-key）。"""
    clean = (base_url or "").strip().rstrip("/").lower()
    if not clean:
        return False
    return "api.anthropic.com" in clean or clean.endswith("/messages")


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


def validate_online_base_url(base_url: str) -> str:
    """仅允许 HTTPS，明确指定本机回环地址时可用 HTTP。"""
    url = (base_url or "").strip().rstrip("/")
    try:
        parsed = urlsplit(url)
        port = parsed.port
        if (not parsed.hostname or parsed.username is not None or port == 0
                or re.search(r"[\s\\\x00-\x1f]", url) or parsed.netloc.endswith(":")):
            raise ValueError
    except ValueError as exc:
        raise OnlineOCRError("config", "API Base URL 格式无效，请检查主机名和端口。") from exc
    if parsed.scheme == "https":
        return url
    if parsed.scheme == "http" and re.fullmatch(
        r"(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]+)?", parsed.netloc, re.IGNORECASE
    ):
        return url
    raise OnlineOCRError("config", "API Base URL 必须使用 HTTPS，仅 localhost、127.0.0.1 或 [::1] 可使用 HTTP。")


def _reject_redirect(resp: requests.Response) -> None:
    if 300 <= resp.status_code < 400:
        raise OnlineOCRError("response", "接口返回重定向，已停止发送。请直接填写最终的 API Base URL。",
                             status_code=resp.status_code)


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
    if "anthropic.com" in clean:
        return "claude"
    if "generativelanguage.googleapis.com" in clean:
        return "gemini"
    if "openai.com" in clean:
        return "openai"
    if "dashscope.aliyuncs.com" in clean:
        return "dashscope"
    if "moonshot.cn" in clean or "moonshot.ai" in clean:
        return "kimi"
    if "bigmodel.cn" in clean:
        return "bigmodel"
    if "volces.com" in clean:
        return "volcengine"
    if "hunyuan.cloud.tencent.com" in clean:
        return "hunyuan"
    if "openrouter.ai" in clean:
        return "openrouter"
    if "siliconflow" in clean:
        return "siliconflow"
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
    ("gemini-3.8-flash", 98),
    ("claude-haiku-5", 96),
    ("claude-sonnet-5", 95),
    ("gpt-6-luna", 95),
    ("gpt-6.1-terra", 94),
    ("qwen3.8-flash", 93),
    ("kimi-k3", 92),
    ("glm-5.3-flash", 91),
    ("doubao-seed-2", 91),
    ("hy4-flash", 90),
    ("vision", 88),
    ("-vl", 86),
    ("vl-", 86),
    ("4v", 84),
    ("4o", 82),
    ("ocr", 80),
    ("flash", 78),
    ("gemini", 74),
    ("claude-", 72),
    ("gpt-5", 70),
    ("gpt-6", 70),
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
    """根据常见服务商 Base URL 推断默认最新快速视觉模型名。"""
    preset_id = detect_preset_id(base_url)
    preset = get_preset_by_id(preset_id)
    if preset is not None and preset.default_model:
        return preset.default_model
    return ""


def _normalize_reasoning_effort(effort: str) -> str:
    clean = (effort or "default").strip().lower()
    return clean if clean in _VALID_REASONING_EFFORTS else "default"


def _build_anthropic_messages_endpoint(base_url: str) -> str:
    clean = (base_url or "").strip().rstrip("/")
    if clean.endswith("/messages"):
        return clean
    if clean.endswith("/v1"):
        return f"{clean}/messages"
    return f"{clean}/v1/messages"


def _apply_openai_reasoning_params(payload: dict, base_url: str, effort: str) -> list[str]:
    """按服务商规范注入思考强度参数，返回新增的参数键列表（便于 400 不支持时回退移除）。"""
    norm = _normalize_reasoning_effort(effort)
    if norm == "default":
        return []

    low_url = (base_url or "").strip().lower()
    added: list[str] = []
    if norm == "none":
        if "dashscope.aliyuncs.com" in low_url:
            payload["enable_thinking"] = False
            added.append("enable_thinking")
        elif any(h in low_url for h in ("deepseek.com", "bigmodel.cn", "volces.com")):
            payload["thinking"] = {"type": "disabled"}
            added.append("thinking")
        else:
            payload["reasoning_effort"] = "none"
            added.append("reasoning_effort")
        return added

    # low / medium / high
    payload["reasoning_effort"] = norm
    added.append("reasoning_effort")
    if "dashscope.aliyuncs.com" in low_url:
        payload["enable_thinking"] = True
        added.append("enable_thinking")
    elif any(h in low_url for h in ("deepseek.com", "bigmodel.cn", "volces.com")):
        payload["thinking"] = {"type": "enabled"}
        added.append("thinking")
    return added


def _apply_anthropic_reasoning_params(payload: dict, effort: str) -> list[str]:
    """按 Anthropic Messages API 规范注入 adaptive thinking 与 output_config.effort。"""
    norm = _normalize_reasoning_effort(effort)
    if norm == "default":
        return []
    added: list[str] = []
    if norm == "none":
        payload["thinking"] = {"type": "disabled"}
        added.append("thinking")
        return added

    payload["thinking"] = {"type": "adaptive"}
    payload["output_config"] = {"effort": norm}
    added.extend(["thinking", "output_config"])
    # 开启思考模式时需放大 max_tokens 且避免强制 temperature=0 引发兼容冲突
    payload["max_tokens"] = max(int(payload.get("max_tokens") or 0), 4096)
    payload.pop("temperature", None)
    return added


def _is_reasoning_param_rejected(status_code: int, body_text: str) -> bool:
    if status_code != 400:
        return False
    low = (body_text or "").lower()
    return any(
        tok in low
        for tok in (
            "reasoning_effort",
            "thinking",
            "enable_thinking",
            "output_config",
            "effort",
            "unrecognized",
            "unknown parameter",
            "extra inputs are not permitted",
        )
    )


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

    clean_url = validate_online_base_url(clean_url)
    target_model = (model or "").strip() or infer_default_model(clean_url)
    if not target_model:
        models = fetch_available_models(clean_url, clean_key, timeout=min(timeout, 12))
        target_model = models[0]

    if is_anthropic_endpoint(clean_url):
        endpoint = _build_anthropic_messages_endpoint(clean_url)
        payload = {
            "model": target_model,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "1"}],
        }
        headers = {
            "x-api-key": clean_key,
            "anthropic-version": _ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        }
    else:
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
        resp = requests.post(endpoint, headers=headers, json=payload, timeout=timeout, allow_redirects=False)
    except Exception as exc:
        raise classify_request_exception(exc, timeout) from exc

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    _reject_redirect(resp)
    if resp.status_code != 200:
        raise classify_http_error(resp.status_code, resp.text, resp.reason)
    try:
        data = resp.json()
    except ValueError as exc:
        raise OnlineOCRError("response", "连接测试未收到合法 JSON 响应。") from exc
    field = "content" if is_anthropic_endpoint(clean_url) else "choices"
    if not isinstance(data, dict) or "error" in data:
        raise OnlineOCRError("response", "连接测试返回错误或无效的 JSON 对象。")
    items = data.get(field)
    first = items[0] if isinstance(items, list) and items else None
    if not isinstance(first, dict) or not (
        isinstance(first.get("message"), dict) if field == "choices"
        else first.get("type") == "text" and isinstance(first.get("text"), str)
    ):
        raise OnlineOCRError("response", f"连接测试响应缺少有效的 {field} 字段。")

    return f"连接成功！模型 {target_model} 可正常调用（响应 {elapsed_ms} ms）"


def _build_models_endpoints(base_url: str) -> list[str]:
    clean = base_url.strip().rstrip("/")
    for suffix in ("/chat/completions", "/messages"):
        if clean.endswith(suffix):
            clean = clean[: -len(suffix)]
    if clean.endswith("/models"):
        return [clean]
    candidates = [f"{clean}/models"]
    if not clean.endswith(("/v1", "/v3", "/v4", "/openai")):
        candidates.append(f"{clean}/v1/models")
    return candidates


def fetch_available_models(
    base_url: str,
    api_key: str,
    timeout: int = 12,
) -> list[str]:
    """调用 OpenAI 或 Anthropic 兼容 /models 接口拉取可用模型，并按视觉能力排序。"""
    if not base_url.strip() or not api_key.strip():
        raise ValueError("请先填写 API Base URL 和 API Key")

    base_url = validate_online_base_url(base_url)
    if is_anthropic_endpoint(base_url):
        headers = {
            "x-api-key": api_key.strip(),
            "anthropic-version": _ANTHROPIC_VERSION,
        }
    else:
        headers = {"Authorization": f"Bearer {api_key.strip()}"}

    last_err = ""
    for url in _build_models_endpoints(base_url):
        try:
            resp = requests.get(url, headers=headers, timeout=timeout, allow_redirects=False)
            _reject_redirect(resp)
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
        except OnlineOCRError:
            raise
        except Exception as exc:
            last_err = classify_request_exception(exc, timeout).user_message

    raise RuntimeError(last_err or "未能获取到可用模型列表")


class OnlineFormulaOCR:
    """调用 OpenAI / Anthropic 视觉大模型 API 识别数学公式（支持可调思考强度）。"""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str = "",
        timeout: int = 25,
        reasoning_effort: str = "default",
    ) -> None:
        self.base_url = str(base_url or "").strip().rstrip("/")
        self.api_key = str(api_key or "").strip()
        self.model = str(model or "").strip()
        self.reasoning_effort = _normalize_reasoning_effort(reasoning_effort)
        try:
            self.timeout = max(5, int(timeout))
        except (TypeError, ValueError):
            self.timeout = 25

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url and self.api_key)

    def _build_endpoint(self) -> str:
        if is_anthropic_endpoint(self.base_url):
            return _build_anthropic_messages_endpoint(self.base_url)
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
        except OnlineOCRError:
            raise
        except Exception:
            pass

        inferred = infer_default_model(self.base_url)
        if inferred:
            self.model = inferred
            return self.model
        raise ValueError("未能自动识别模型名称，请在设置中点击「自动获取」或手动填写视觉模型名")

    def _post_with_reasoning_fallback(
        self,
        endpoint: str,
        headers: dict[str, str],
        payload: dict,
        reasoning_keys: list[str],
    ) -> requests.Response:
        try:
            resp = requests.post(endpoint, headers=headers, json=payload, timeout=self.timeout, allow_redirects=False)
        except Exception as exc:
            raise classify_request_exception(exc, self.timeout) from exc

        _reject_redirect(resp)
        if reasoning_keys and _is_reasoning_param_rejected(resp.status_code, resp.text):
            retry_payload = {k: v for k, v in payload.items() if k not in reasoning_keys}
            try:
                resp = requests.post(endpoint, headers=headers, json=retry_payload, timeout=self.timeout, allow_redirects=False)
            except Exception as exc:
                raise classify_request_exception(exc, self.timeout) from exc
            _reject_redirect(resp)
        return resp

    def recognize(
        self,
        image: Image.Image,
        progress_cb: ProgressCallback | None = None,
        strip_bold: bool = False,
    ) -> RecognizeResult:
        if not self.is_configured:
            raise ValueError("尚未在设置中填写 API Base URL 和 API Key")

        self.base_url = validate_online_base_url(self.base_url)
        model_name = self._resolve_model_name(progress_cb=progress_cb)

        if progress_cb:
            effort_suffix = (
                f" · 思考:{self.reasoning_effort}"
                if self.reasoning_effort != "default"
                else ""
            )
            progress_cb(f"正在调用在线高精度模型（{model_name}{effort_suffix}）识别...")

        processed, inverted = preprocess_formula_image(
            image, auto_invert_dark=True, trim_whitespace=True, pad=12
        )
        bio = io.BytesIO()
        processed.save(bio, format="PNG")
        b64_png = base64.b64encode(bio.getvalue()).decode("ascii")

        use_anthropic = is_anthropic_endpoint(self.base_url)
        endpoint = self._build_endpoint()

        if use_anthropic:
            payload: dict = {
                "model": model_name,
                "max_tokens": 2048,
                "temperature": 0.0,
                "system": _SYSTEM_PROMPT,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": b64_png,
                                },
                            },
                            {
                                "type": "text",
                                "text": "请精准识别这张图片中的数学公式并输出纯 LaTeX 代码。",
                            },
                        ],
                    }
                ],
            }
            reasoning_keys = _apply_anthropic_reasoning_params(payload, self.reasoning_effort)
            headers = {
                "x-api-key": self.api_key,
                "anthropic-version": _ANTHROPIC_VERSION,
                "Content-Type": "application/json",
            }
        else:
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
            reasoning_keys = _apply_openai_reasoning_params(
                payload, self.base_url, self.reasoning_effort
            )
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }

        t0 = time.perf_counter()
        resp = self._post_with_reasoning_fallback(endpoint, headers, payload, reasoning_keys)
        elapsed_ms = int(round((time.perf_counter() - t0) * 1000))

        if resp.status_code != 200:
            raise classify_http_error(resp.status_code, resp.text, resp.reason)

        data = resp.json()
        if use_anthropic:
            if data.get("stop_reason") == "max_tokens":
                raise OnlineOCRError("response", "在线识别达到输出长度上限，公式已被截断。")
            blocks = data.get("content")
            if not isinstance(blocks, list) or not blocks:
                raise RuntimeError("Anthropic 接口未返回有效 content 内容块")
            parts = [
                str(block.get("text") or "")
                for block in blocks
                if isinstance(block, dict) and block.get("type") == "text"
            ]
            raw_text = "\n".join(parts).strip()
            if not raw_text:
                raise RuntimeError("Anthropic 模型未返回有效公式文本")
        else:
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError("在线接口未返回有效 choices")

            first_choice = choices[0] if isinstance(choices[0], dict) else {}
            if first_choice.get("finish_reason") == "length":
                raise OnlineOCRError("response", "在线识别达到输出长度上限，公式已被截断。")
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
