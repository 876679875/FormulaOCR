"""一键打包脚本：构建 PyInstaller 产物、编译 Inno Setup 完整/增量安装包并生成校验清单。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from formula_ocr import GITHUB_REPO, RUNTIME_REVISION, __version__  # noqa: E402
from formula_ocr.ocr_engine import DEFAULT_HF_REPO, DEFAULT_LOCAL_MODEL_SUBDIR  # noqa: E402


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def find_iscc() -> Path | None:
    found = shutil.which("ISCC") or shutil.which("iscc")
    if found:
        return Path(found)
    candidates = [
        Path(r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"),
        Path(r"C:\Program Files\Inno Setup 6\ISCC.exe"),
    ]
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidates.append(Path(local_app) / "Programs" / "Inno Setup 6" / "ISCC.exe")
    for p in candidates:
        if p.exists():
            return p
    return None


def ensure_model_dir(model_dir: Path, allow_download: bool) -> None:
    enc = model_dir / "encoder_model.onnx"
    dec = model_dir / "decoder_model.onnx"
    if enc.exists() and dec.exists():
        return
    if not allow_download:
        raise FileNotFoundError(
            f"未找到本地 ONNX 模型：{model_dir}（可加 --download-model 自动拉取）"
        )
    from huggingface_hub import snapshot_download

    model_dir.mkdir(parents=True, exist_ok=True)
    print(f"[build] Downloading {DEFAULT_HF_REPO} -> {model_dir} ...")
    snapshot_download(
        repo_id=DEFAULT_HF_REPO,
        local_dir=str(model_dir),
    )


def run_cmd(cmd: list[str], cwd: Path = PROJECT_ROOT) -> None:
    print(f"[build] Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(cwd), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"命令执行失败（exit={proc.returncode}）：{' '.join(cmd)}")


def build_manifest(
    *,
    version: str,
    repo: str,
    runtime_revision: int,
    notes: str,
    setup_exe: Path,
    update_exe: Path,
) -> dict:
    tag = f"v{version}"
    base_dl = f"https://github.com/{repo}/releases/download/{tag}"
    return {
        "version": version,
        "tag": tag,
        "runtime_revision": runtime_revision,
        "release_url": f"https://github.com/{repo}/releases/tag/{tag}",
        "notes": notes.strip() or f"FormulaOCR v{version} 正式发布。",
        "installer": {
            "name": setup_exe.name,
            "url": f"{base_dl}/{setup_exe.name}",
            "sha256": compute_sha256(setup_exe),
            "size": setup_exe.stat().st_size,
        },
        "patch": {
            "name": update_exe.name,
            "url": f"{base_dl}/{update_exe.name}",
            "sha256": compute_sha256(update_exe),
            "size": update_exe.stat().st_size,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="构建 FormulaOCR Windows 安装包")
    parser.add_argument("--version", default=__version__, help="发布版本号（默认读取 __version__）")
    parser.add_argument("--notes", default="", help="本次更新说明")
    parser.add_argument("--download-model", action="store_true", help="模型缺失时从 Hugging Face 自动拉取")
    parser.add_argument("--skip-pyinstaller", action="store_true", help="跳过 PyInstaller，直接复用 dist/FormulaOCR")
    parser.add_argument("--update-manifest", action="store_true", help="同步覆写仓库根目录 latest.json")
    args = parser.parse_args()

    version = args.version.strip().lstrip("vV")
    model_dir = PROJECT_ROOT / "models" / DEFAULT_LOCAL_MODEL_SUBDIR
    dist_app_dir = PROJECT_ROOT / "dist" / "FormulaOCR"
    output_dir = PROJECT_ROOT / "release_out"

    ensure_model_dir(model_dir, allow_download=args.download_model)

    if not args.skip_pyinstaller:
        run_cmd(
            [
                sys.executable,
                "-m",
                "PyInstaller",
                str(PROJECT_ROOT / "formula_ocr.spec"),
                "--clean",
                "--noconfirm",
            ]
        )

    if not (dist_app_dir / "FormulaOCR.exe").exists():
        raise FileNotFoundError(f"未找到打包后的 FormulaOCR.exe：{dist_app_dir}")

    # 严格清理可能存在的运行期 data 目录，避免隐私进入安装包
    leaked_data = dist_app_dir / "data"
    if leaked_data.exists():
        shutil.rmtree(leaked_data)

    iscc = find_iscc()
    if iscc is None:
        raise FileNotFoundError(
            "未检测到 Inno Setup 6（ISCC.exe）。可运行 `winget install JRSoftware.InnoSetup` 安装后再试。"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    common_defs = [
        f"/DMyAppVersion={version}",
        f"/DSourceDistDir={dist_app_dir}",
        f"/DOutputDir={output_dir}",
    ]

    run_cmd(
        [
            str(iscc),
            *common_defs,
            f"/DModelDir={model_dir}",
            str(PROJECT_ROOT / "installer" / "formula_ocr.iss"),
        ]
    )
    run_cmd(
        [
            str(iscc),
            *common_defs,
            str(PROJECT_ROOT / "installer" / "formula_ocr_patch.iss"),
        ]
    )

    setup_exe = output_dir / f"FormulaOCR-v{version}-Setup.exe"
    update_exe = output_dir / f"FormulaOCR-v{version}-Update.exe"
    if not setup_exe.exists() or not update_exe.exists():
        raise FileNotFoundError("Inno Setup 未生成预期的 Setup.exe / Update.exe")

    manifest = build_manifest(
        version=version,
        repo=GITHUB_REPO,
        runtime_revision=RUNTIME_REVISION,
        notes=args.notes,
        setup_exe=setup_exe,
        update_exe=update_exe,
    )

    sums_lines = [
        f"{manifest['installer']['sha256']}  {setup_exe.name}",
        f"{manifest['patch']['sha256']}  {update_exe.name}",
    ]
    (output_dir / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    (output_dir / "latest.json").write_text(manifest_text, encoding="utf-8")
    if args.update_manifest:
        (PROJECT_ROOT / "latest.json").write_text(manifest_text, encoding="utf-8")

    print("[build] Done!")
    print(f"  Setup : {setup_exe} ({setup_exe.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"  Update: {update_exe} ({update_exe.stat().st_size / 1024 / 1024:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
