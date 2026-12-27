"""本地公式识别引擎封装（直连 Pix2Text MFR-1.5 ONNX 模型，支持硬件自动探测与回退）。"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

import numpy as np
from PIL import Image, ImageOps

from .storage import (
    DeviceMode,
    get_default_data_dir,
    get_resource_roots,
    normalize_latex,
)

ProgressCallback = Callable[[str], None]

DEFAULT_HF_REPO = "breezedeus/pix2text-mfr-1.5"
DEFAULT_LOCAL_MODEL_SUBDIR = "mfr-1.5-onnx"


@dataclass
class HardwareStatus:
    has_nvidia_gpu: bool
    gpu_name: str
    available_providers: list[str]
    cuda_available: bool
    recommended_device: Literal["cuda", "cpu"]
    detail: str


@dataclass
class RecognizeResult:
    latex: str
    raw_latex: str
    device: str
    elapsed_ms: int
    inverted: bool = False


def _query_nvidia_gpu_name() -> str:
    """尽力通过 nvidia-smi 读取显卡型号，失败返回空字符串。"""
    if shutil.which("nvidia-smi") is None:
        return ""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode == 0:
            lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
            if lines:
                return lines[0]
    except Exception:
        pass
    return ""


def detect_hardware() -> HardwareStatus:
    """探测本机 GPU 与 ONNX Runtime 执行后端可用性。"""
    gpu_name = _query_nvidia_gpu_name()
    has_nvidia = bool(gpu_name)
    providers: list[str] = []

    try:
        import onnxruntime as ort

        providers = list(ort.get_available_providers())
    except Exception as exc:
        return HardwareStatus(
            has_nvidia_gpu=has_nvidia,
            gpu_name=gpu_name,
            available_providers=[],
            cuda_available=False,
            recommended_device="cpu",
            detail=f"未检测到 onnxruntime（{exc}），默认使用 CPU",
        )

    cuda_available = "CUDAExecutionProvider" in providers
    if cuda_available:
        detail = f"已启用 CUDA 加速（{gpu_name or 'NVIDIA GPU'}）"
        rec: Literal["cuda", "cpu"] = "cuda"
    elif has_nvidia:
        detail = f"检测到 {gpu_name}，当前使用轻量 ONNX CPU 推理"
        rec = "cpu"
    else:
        detail = "使用 ONNX CPU 推理模式"
        rec = "cpu"

    return HardwareStatus(
        has_nvidia_gpu=has_nvidia,
        gpu_name=gpu_name,
        available_providers=providers,
        cuda_available=cuda_available,
        recommended_device=rec,
        detail=detail,
    )


def preprocess_formula_image(
    image: Image.Image,
    auto_invert_dark: bool = True,
    trim_whitespace: bool = True,
    pad: int = 12,
) -> tuple[Image.Image, bool]:
    """预处理公式截图：处理透明底、暗黑背景自动反色、紧裁多余白边并补充适度留白。"""
    img = image
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(rgba)
        rgb = bg.convert("RGB")
    else:
        rgb = img.convert("RGB")

    inverted = False
    if auto_invert_dark:
        gray = np.asarray(rgb.convert("L"), dtype=np.float32)
        if gray.size > 0:
            mean_val = float(gray.mean())
            border = np.concatenate(
                [gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]]
            )
            border_median = float(np.median(border))
            if mean_val < 110.0 and border_median < 100.0:
                rgb = ImageOps.invert(rgb)
                inverted = True

    if trim_whitespace:
        gray_f = np.asarray(rgb.convert("L"), dtype=np.float32)
        if gray_f.size > 0:
            border = np.concatenate(
                [gray_f[0, :], gray_f[-1, :], gray_f[:, 0], gray_f[:, -1]]
            )
            bg_val = float(np.median(border))
            fg_mask = np.abs(gray_f - bg_val) > 18.0
            if fg_mask.any():
                ys, xs = np.where(fg_mask)
                left, right = int(xs.min()), int(xs.max()) + 1
                top, bottom = int(ys.min()), int(ys.max()) + 1
                rgb = rgb.crop((left, top, right, bottom))

    if pad > 0:
        rgb = ImageOps.expand(rgb, border=pad, fill=(255, 255, 255))

    return rgb, inverted


def strip_bold_latex(text: str) -> str:
    """安全剥离常规粗体指令（支持嵌套花括号），保留 \\mathbb 等数学黑板体符号。"""
    if not text:
        return text

    # 先将旧式 {\bf ...} 统一转为 \mathbf{...}
    text = re.sub(r"\{\s*\\bf\s+([^{}]+?)\s*\}", r"\\mathbf{\1}", text)

    bold_cmds = ("\\mathbf", "\\boldsymbol", "\\bm", "\\textbf")
    for _ in range(5):
        changed = False
        i = 0
        out: list[str] = []
        n = len(text)
        while i < n:
            matched_cmd = None
            for cmd in bold_cmds:
                if text.startswith(cmd, i):
                    after = i + len(cmd)
                    if after < n and text[after].isalpha():
                        continue
                    matched_cmd = cmd
                    break
            if matched_cmd is None:
                out.append(text[i])
                i += 1
                continue

            j = i + len(matched_cmd)
            while j < n and text[j].isspace():
                j += 1
            if j < n and text[j] == "{":
                depth = 1
                k = j + 1
                while k < n and depth > 0:
                    if text[k] == "{" and (k == 0 or text[k - 1] != "\\"):
                        depth += 1
                    elif text[k] == "}" and (k == 0 or text[k - 1] != "\\"):
                        depth -= 1
                    k += 1
                if depth == 0:
                    inner = text[j + 1 : k - 1].strip()
                    prefix_str = "".join(out)
                    prefix_rstripped = prefix_str.rstrip()
                    needs_group = (
                        bool(prefix_rstripped)
                        and prefix_rstripped[-1] in ("^", "_")
                        and len(inner) > 1
                        and not (inner.startswith("{") and inner.endswith("}"))
                    )
                    # 后置上下标必须作用于整个基底，单个字母或控制词无需额外分组。
                    if text[k:].lstrip().startswith(("^", "_")):
                        needs_group = needs_group or not re.fullmatch(r"[^_^]|\\[a-zA-Z]+", inner)
                    if needs_group:
                        replacement = "{" + inner + "}"
                    else:
                        replacement = inner
                        # 保护前序控制序列与首字母边界（如 \sin\mathbf{x} -> \sin x）
                        if (
                            re.search(r"\\[A-Za-z]+$", prefix_str)
                            and replacement
                            and replacement[0].isalpha()
                        ):
                            replacement = " " + replacement
                        # 保护内部末尾控制序列与后续字母边界（如 \mathbf{\alpha}x -> \alpha x）
                        if (
                            k < n
                            and text[k].isalpha()
                            and re.search(r"\\[A-Za-z]+$", replacement)
                        ):
                            replacement = replacement + " "
                    out.append(replacement)
                    i = k
                    changed = True
                    continue
            out.append(text[i])
            i += 1
        text = "".join(out)
        if not changed:
            break
    return text


def post_process_latex(text: str, strip_bold: bool = False) -> str:
    """清洗模型输出的冗余空白、空上下标、非标准撇号、全角引号与兼容指令。"""
    text = normalize_latex(text)
    if not text:
        return ""

    # 统一全角/Unicode 弯引号与数学撇号为标准半角撇号
    unicode_prime_map = (
        ("”", "''"),
        ("“", "''"),
        ("″", "''"),
        ("’", "'"),
        ("‘", "'"),
        ("′", "'"),
    )
    for bad, good in unicode_prime_map:
        text = text.replace(bad, good)

    # 去除行首多余的上标或下标包裹
    text = re.sub(r"^\^\s*\{\s*(.*?)\s*\}", r"\1", text).strip()
    text = re.sub(r"^_\s*\{\s*(.*?)\s*\}", r"\1", text).strip()

    # 去除尾部多余的 LaTeX 空白指令
    trailing_ws = (
        r"(?:\\ +|\\quad\s*|\\qquad\s*|\\,\s*|\\:\s*|\\;\s*"
        r"|\\enspace\s*|\\thinspace\s*|\\!\s*)+$"
    )
    text = re.sub(trailing_ws, "", text).strip()

    # 修正非法转义符号
    for illegal, legal in (
        (r"\\\.", r"\\ ."),
        (r"\\=", r"\\ ="),
        (r"\\-", r"\\ -"),
    ):
        text = re.sub(illegal, legal, text)

    # 清除空的上下标或修饰符
    empty_patterns = (
        r"\\hat\s*\{\s*\}",
        r"\^\s*\{\s*\}",
        r"_\s*\{\s*\}",
        r"\\text\s*\{\s*\}",
        r"\\tilde\s*\{\s*\}",
        r"\\bar\s*\{\s*\}",
        r"\\vec\s*\{\s*\}",
        r"\\overline\s*\{\s*\}",
        r"\\dot\s*\{\s*\}",
        r"\\ddot\s*\{\s*\}",
        r"\\widehat\s*\{\s*\}",
        r"\\widetilde\s*\{\s*\}",
    )
    for _ in range(5):
        updated = text
        for pat in empty_patterns:
            updated = re.sub(pat, "", updated)
        updated = updated.strip()
        if updated == text:
            break
        text = updated

    # 规范化模型输出的各类嵌套或混用撇号，避免 Word 渲染成高低错位 '′ 或弯引号
    prime_fixes = (
        (r"\^\s*\{\s*'\s*\^\s*\{\s*\\prime\s*\}\s*\}", "''"),
        (r"\^\s*\{\s*\\prime\s*\^\s*\{\s*\\prime\s*\}\s*\}", "''"),
        (r"\^\s*\{\s*\\prime\s*\\prime\s*\}", "''"),
        (r"\^\s*\{\s*'\s*'\s*\}", "''"),
        (r'\^\s*\{\s*"\s*\}', "''"),
        (r"'\s*\^\s*\{\s*\\prime\s*\}", "''"),
        (r"\^\s*\{\s*\\prime\s*\}\s*'", "''"),
        (r"'\s*\^\s*\\prime(?![a-zA-Z])", "''"),
        (r"\^\s*\\prime\s*'", "''"),
        (r"\^\s*\{\s*'\s*\}", "'"),
        (r"\^\s*\{\s*\\prime\s*\}", "'"),
        (r'\^\s*"', "''"),
        (r"\^\s*''", "''"),
        (r"\^\s*'", "'"),
        (r'([A-Za-z0-9\}])"', r"\1''"),
    )
    for pat, repl in prime_fixes:
        text = re.sub(pat, repl, text)

    # 将不断行空格 ~ 转为标准 LaTeX 空格，避免 Word 显示为小圆圈 °
    text = re.sub(r"(?<!\\)~", r"\\ ", text)

    # 统一兼容性更好的标准指令
    text = re.sub(r"\\cfrac(?![a-zA-Z])", r"\\frac", text)
    text = re.sub(r"\{\s*\\bf\s+([^{}]+?)\s*\}", r"\\mathbf{\1}", text)
    text = re.sub(r"\{\s*\\tt\s+([^{}]+?)\s*\}", r"\\mathrm{\1}", text)

    # 将纯英文/数字的 \text{...} 转为 \mathrm{...}（词间空格转为 \ ），
    # 避免 Word 公式套用文档正文字体导致字体不统一；含中文的 \text{...} 保持不变
    def _ascii_text_to_mathrm(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if not inner:
            return ""
        spaced = re.sub(r"\s+", r"\\ ", inner)
        return f"\\mathrm{{{spaced}}}"

    text = re.sub(
        r"\\text\s*\{\s*([A-Za-z0-9][A-Za-z0-9\s\-_.]*)\s*\}",
        _ascii_text_to_mathrm,
        text,
    )

    if strip_bold:
        text = strip_bold_latex(text)

    # 统一单字母变量的正斜体：除微分号 \mathrm{d} 外，将单字母 \mathrm{x} 还原为标准数学斜体 x
    # （保留多字母单词/下标如 \mathrm{HF}、\mathrm{mean} 为正体，并保护前序命令如 \sin\mathrm{x} -> \sin x）
    def _replace_single_mathrm(match: re.Match[str]) -> str:
        letter = match.group(1)
        before = match.string[: match.start()]
        if re.search(r"\\[A-Za-z]+$", before):
            return " " + letter
        return letter

    text = re.sub(
        r"\\mathrm\s*\{\s*([A-Za-ce-z])\s*\}",
        _replace_single_mathrm,
        text,
    )
    # 清理类似 \mathrm{H F} 内部被模型拆散的单字母空格
    text = re.sub(
        r"\\mathrm\s*\{\s*([A-Za-z](?:\s+[A-Za-z])+)\s*\}",
        lambda m: r"\mathrm{" + re.sub(r"\s+", "", m.group(1)) + "}",
        text,
    )

    # 清理 aligned 末尾多余的空换行 \\，若整体仅单行则剥离多余的 aligned 包裹
    text = re.sub(r"\\\\\s*(?=\\end\{aligned\})", "", text)
    aligned_match = re.fullmatch(
        r"\\begin\{aligned\}(.*?)\\end\{aligned\}", text, flags=re.DOTALL
    )
    if aligned_match:
        inner = aligned_match.group(1).strip()
        # 仅最外层的换行和 & 属于 aligned，矩阵内部分隔符及 \& 原样保留。
        depth = 0
        chars = list(inner)
        for token in re.finditer(r"\\(begin|end)\s*\{[^{}]+\}|\\\\|\\&|&", inner):
            if token[1] == "begin":
                depth += 1
            elif token[1] == "end":
                depth -= 1
                if depth < 0:
                    break
            elif depth == 0 and token[0] == r"\\":
                break
            elif depth == 0 and token[0] == "&":
                chars[token.start()] = " "
        else:
            if depth == 0:
                text = "".join(chars).strip()

    # 清理多余空格（保留命令与后续字母间必需空格）
    text = re.sub(r"\\([a-zA-Z]+) (?=[a-zA-Z])", r"\\\1 ", text)
    text = re.sub(r"\\([a-zA-Z]+)\s+(?![a-zA-Z])", r"\\\1", text)
    text = re.sub(r"(\{)\s+", r"\1", text)
    text = re.sub(r"\s+(\})", r"\1", text)
    text = re.sub(r"\}\s+\{", "}{", text)
    text = re.sub(r"(?<=[^\\])\s*([+\-=])\s*", r"\1", text)
    text = re.sub(r"\s*(\^|_)\s*", r"\1", text)
    text = re.sub(r"\s+", " ", text)

    return normalize_latex(text)


class _OnnxMfrRunner:
    """纯 ONNX Runtime + NumPy + tokenizers 推理实例（零 PyTorch/Transformers 依赖）。"""

    def __init__(self, model_dir: str, device: str) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_path = Path(model_dir)
        self.device = device
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if device == "cuda"
            else ["CPUExecutionProvider"]
        )

        # 读取预处理配置（对齐 DeiTImageProcessor 参数）
        pre_cfg_path = model_path / "preprocessor_config.json"
        pre_cfg = (
            json.loads(pre_cfg_path.read_text(encoding="utf-8"))
            if pre_cfg_path.exists()
            else {}
        )
        size_cfg = pre_cfg.get("size") or {}
        self._target_height = int(size_cfg.get("height", 384))
        self._target_width = int(size_cfg.get("width", 384))
        self._resample = Image.Resampling(int(pre_cfg.get("resample", 3)))
        self._rescale_factor = float(pre_cfg.get("rescale_factor", 1.0 / 255.0))
        self._mean = np.array(
            pre_cfg.get("image_mean", [0.5, 0.5, 0.5]), dtype=np.float32
        ).reshape(3, 1, 1)
        self._std = np.array(
            pre_cfg.get("image_std", [0.5, 0.5, 0.5]), dtype=np.float32
        ).reshape(3, 1, 1)

        # 读取解码配置
        cfg_path = model_path / "config.json"
        gen_cfg_path = model_path / "generation_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        gen_cfg = (
            json.loads(gen_cfg_path.read_text(encoding="utf-8"))
            if gen_cfg_path.exists()
            else {}
        )
        self._decoder_start_token_id = int(
            gen_cfg.get("decoder_start_token_id", cfg.get("decoder_start_token_id", 1))
        )
        self._eos_token_id = int(
            gen_cfg.get("eos_token_id", cfg.get("eos_token_id", 2))
        )
        self._max_new_tokens = min(int(gen_cfg.get("max_new_tokens", 512)), 512)

        # 加载纯 Rust 后端分词器
        tok_path = model_path / "tokenizer.json"
        if not tok_path.exists():
            raise FileNotFoundError(f"缺少分词器文件：{tok_path}")
        self._tokenizer = Tokenizer.from_file(str(tok_path))

        # 加载 ONNX Encoder 与 Decoder
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._encoder = ort.InferenceSession(
            str(model_path / "encoder_model.onnx"),
            sess_options=sess_opts,
            providers=providers,
        )
        self._decoder = ort.InferenceSession(
            str(model_path / "decoder_model.onnx"),
            sess_options=sess_opts,
            providers=providers,
        )
        self._enc_input_name = self._encoder.get_inputs()[0].name
        self._dec_ids_name = self._decoder.get_inputs()[0].name
        self._dec_enc_name = self._decoder.get_inputs()[1].name

    def _prepare_pixel_values(self, image: Image.Image) -> np.ndarray:
        resized = image.convert("RGB").resize(
            (self._target_width, self._target_height), resample=self._resample
        )
        arr = np.asarray(resized, dtype=np.float32) * self._rescale_factor
        # HWC -> CHW，并做通道归一化
        chw = np.transpose(arr, (2, 0, 1))
        norm = (chw - self._mean) / self._std
        return np.expand_dims(norm, axis=0).astype(np.float32, copy=False)

    def recognize(self, image: Image.Image) -> str:
        pixel_values = self._prepare_pixel_values(image)
        encoder_hidden_states = self._encoder.run(
            None, {self._enc_input_name: pixel_values}
        )[0]

        token_ids: list[int] = [self._decoder_start_token_id]
        for _ in range(self._max_new_tokens):
            input_ids = np.array([token_ids], dtype=np.int64)
            logits = self._decoder.run(
                None,
                {
                    self._dec_ids_name: input_ids,
                    self._dec_enc_name: encoder_hidden_states,
                },
            )[0]
            next_token = int(np.argmax(logits[0, -1, :]))
            token_ids.append(next_token)
            if next_token == self._eos_token_id:
                break
        else:
            raise RuntimeError("本地识别达到最大长度，未遇到 EOS，公式已被截断。")

        return self._tokenizer.decode(token_ids, skip_special_tokens=True)


REQUIRED_MODEL_FILES: tuple[str, ...] = (
    "encoder_model.onnx",
    "decoder_model.onnx",
    "tokenizer.json",
)


def is_model_dir_complete(model_dir: Path) -> bool:
    """检查本地 ONNX 模型目录是否包含完整的编码器、解码器与分词器文件。"""
    return all(
        (model_dir / name).is_file() and (model_dir / name).stat().st_size > 0
        for name in REQUIRED_MODEL_FILES
    )


class StaleModelLoadError(RuntimeError):
    """加载期间配置已改变，丢弃旧模型。"""


class FormulaOCREngine:
    """线程安全的本地公式识别引擎（配置状态锁与推理执行锁分离，避免阻塞 UI）。"""

    def __init__(
        self,
        device_mode: DeviceMode = "auto",
        hf_endpoint: str = "",
        model_dir: str = "",
    ) -> None:
        self._state_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._config_gen = 0
        self._device_mode: DeviceMode = device_mode
        self._hf_endpoint = str(hf_endpoint or "").strip()
        self._model_dir = str(model_dir or "").strip()
        self._model = None
        self._active_device: str = "cpu"
        self._fallback_reason: str = ""
        self._hardware: HardwareStatus | None = None

    @property
    def active_device(self) -> str:
        with self._state_lock:
            return self._active_device

    @property
    def fallback_reason(self) -> str:
        with self._state_lock:
            return self._fallback_reason

    @property
    def is_loaded(self) -> bool:
        with self._state_lock:
            return self._model is not None

    @property
    def hardware(self) -> HardwareStatus:
        if self._hardware is None:
            self._hardware = detect_hardware()
        return self._hardware

    def get_model_cache_dir(self, model_dir_override: str | None = None) -> Path:
        custom_dir = (
            model_dir_override
            if model_dir_override is not None
            else self._model_dir
        )
        if custom_dir:
            return Path(custom_dir)
        candidates = [
            root / "models" / DEFAULT_LOCAL_MODEL_SUBDIR
            for root in get_resource_roots()
        ]
        data_model_dir = get_default_data_dir() / "models" / DEFAULT_LOCAL_MODEL_SUBDIR
        if data_model_dir not in candidates:
            candidates.append(data_model_dir)
        for path in candidates:
            if is_model_dir_complete(path):
                return path
        return candidates[0]

    def configure(
        self,
        device_mode: DeviceMode | None = None,
        hf_endpoint: str | None = None,
        model_dir: str | None = None,
    ) -> bool:
        """更新配置（不等待长耗时推理锁），若核心推理参数变化则标记需要重新加载模型。"""
        need_reload = False
        with self._state_lock:
            if device_mode is not None and device_mode != self._device_mode:
                self._device_mode = device_mode
                need_reload = True
            if hf_endpoint is not None and str(hf_endpoint).strip() != self._hf_endpoint:
                self._hf_endpoint = str(hf_endpoint).strip()
                if self._model is None:
                    need_reload = True
            if model_dir is not None and str(model_dir).strip() != self._model_dir:
                self._model_dir = str(model_dir).strip()
                need_reload = True
            if need_reload:
                self._config_gen += 1
                self._model = None
        return need_reload

    def _resolve_target_device(self, device_mode: DeviceMode | None = None) -> Literal["cuda", "cpu"]:
        mode = device_mode if device_mode is not None else self._device_mode
        if mode == "cpu":
            return "cpu"
        hw = self.hardware
        if mode == "cuda":
            return "cuda" if hw.cuda_available else "cpu"
        return hw.recommended_device

    def _ensure_model_files(
        self,
        progress_cb: ProgressCallback | None = None,
        *,
        hf_endpoint: str | None = None,
        model_dir_override: str | None = None,
    ) -> str:
        target_dir = self.get_model_cache_dir(model_dir_override=model_dir_override)
        if is_model_dir_complete(target_dir):
            return str(target_dir)

        # 若安装目录模型只读不可写，自动回退到可写的数据目录下下载修复
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target_dir, prefix=".write_probe_", delete=True) as probe:
                probe.write(b"ok")
        except OSError:
            target_dir = get_default_data_dir() / "models" / DEFAULT_LOCAL_MODEL_SUBDIR
            target_dir.mkdir(parents=True, exist_ok=True)
            if is_model_dir_complete(target_dir):
                return str(target_dir)

        if progress_cb:
            progress_cb("首次运行或模型不完整，正在下载本地公式识别模型 mfr-1.5 (ONNX)...")

        from huggingface_hub import snapshot_download

        custom_ep = (
            hf_endpoint.strip()
            if hf_endpoint is not None
            else self._hf_endpoint
        )
        endpoints: list[str] = []
        if custom_ep:
            endpoints.append(custom_ep)
            endpoints.append("https://huggingface.co")
        else:
            endpoints.append("https://huggingface.co")
            endpoints.append("https://hf-mirror.com")

        last_exc: Exception | None = None
        for idx, ep in enumerate(endpoints):
            try:
                if idx > 0 and progress_cb:
                    progress_cb("首选源下载失败，正在自动切换备选源重试...")
                # 公开模型显式设置 token=False，避免向第三方镜像发送用户本地 HF 凭据
                snapshot_download(
                    repo_id=DEFAULT_HF_REPO,
                    local_dir=str(target_dir),
                    endpoint=ep,
                    token=False,
                )
                if not is_model_dir_complete(target_dir):
                    raise RuntimeError(f"模型下载后缺少必需文件：{REQUIRED_MODEL_FILES}")
                return str(target_dir)
            except Exception as exc:
                last_exc = exc

        assert last_exc is not None
        raise last_exc

    def _build_backend_model(
        self,
        device: str,
        progress_cb: ProgressCallback | None = None,
    ):
        """确保模型文件就绪并初始化 ONNX 推理器（不修改全局 HF_ENDPOINT）。"""
        with self._state_lock:
            ep = self._hf_endpoint
            mdir = self._model_dir
        model_path = self._ensure_model_files(
            progress_cb=progress_cb,
            hf_endpoint=ep,
            model_dir_override=mdir,
        )
        return _OnnxMfrRunner(model_dir=model_path, device=device)

    def load(self, progress_cb: ProgressCallback | None = None) -> str:
        """加载公式识别模型，CUDA 失败时自动回退到 CPU。"""
        with self._infer_lock:
            with self._state_lock:
                if self._model is not None:
                    return self._active_device
                gen = self._config_gen
                device_mode = self._device_mode

            fallback_reason = ""
            target = self._resolve_target_device(device_mode)

            if device_mode == "cuda" and not self.hardware.cuda_available:
                fallback_reason = "当前 ONNX Runtime 不支持 CUDA，已自动回退到 CPU"

            if progress_cb:
                progress_cb(f"正在加载本地公式模型 mfr-1.5（{target.upper()}）...")

            try:
                built_model = self._build_backend_model(target, progress_cb=progress_cb)
                active_device = target
            except Exception as first_exc:
                if target != "cpu":
                    fallback_reason = f"GPU 初始化失败（{first_exc}），已自动回退到 CPU"
                    if progress_cb:
                        progress_cb("GPU 初始化失败，正在自动切换到 CPU 加载模型...")
                    built_model = self._build_backend_model("cpu", progress_cb=progress_cb)
                    active_device = "cpu"
                else:
                    raise

            with self._state_lock:
                if self._config_gen != gen:
                    raise StaleModelLoadError("模型加载期间配置已变化，旧加载结果已丢弃")
                self._model = built_model
                self._active_device = active_device
                self._fallback_reason = fallback_reason
                return self._active_device

    @staticmethod
    def _extract_latex_text(raw_output) -> str:
        if isinstance(raw_output, str):
            return raw_output
        if isinstance(raw_output, dict):
            return str(raw_output.get("text", ""))
        if isinstance(raw_output, list) and raw_output:
            first = raw_output[0]
            if isinstance(first, dict):
                return str(first.get("text", ""))
            return str(first)
        return str(raw_output or "")

    def recognize(
        self,
        image: Image.Image,
        progress_cb: ProgressCallback | None = None,
        strip_bold: bool = False,
    ) -> RecognizeResult:
        """识别单张公式图片，返回规范化后的 LaTeX 与耗时信息。"""
        with self._state_lock:
            model = self._model
            device_used = self._active_device

        if model is None:
            self.load(progress_cb=progress_cb)
            with self._state_lock:
                model = self._model
                device_used = self._active_device

        if model is None:
            raise RuntimeError("公式识别模型尚未加载")

        processed, inverted = preprocess_formula_image(image)
        if progress_cb:
            progress_cb(f"正在识别公式（{device_used.upper()}）...")

        with self._infer_lock:
            t0 = time.perf_counter()
            raw_out = model.recognize(processed)
            elapsed_ms = int(round((time.perf_counter() - t0) * 1000))

        raw_text = self._extract_latex_text(raw_out).strip()
        cleaned = post_process_latex(raw_text, strip_bold=strip_bold)
        if not cleaned:
            raise RuntimeError("本地识别清洗后公式为空")
        return RecognizeResult(
            latex=cleaned,
            raw_latex=raw_text,
            device=device_used,
            elapsed_ms=elapsed_ms,
            inverted=inverted,
        )
