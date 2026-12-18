"""Windows 原生全局快捷键监听模块（基于 Win32 RegisterHotKey）。"""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes

from PySide6.QtCore import QAbstractNativeEventFilter, QObject, Signal

WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

_MODIFIER_MAP = {
    "ALT": MOD_ALT,
    "CTRL": MOD_CONTROL,
    "CONTROL": MOD_CONTROL,
    "SHIFT": MOD_SHIFT,
    "WIN": MOD_WIN,
    "META": MOD_WIN,
}

_SPECIAL_VK_MAP = {
    "SPACE": 0x20,
    "TAB": 0x09,
    "ENTER": 0x0D,
    "RETURN": 0x0D,
    "ESC": 0x1B,
    "ESCAPE": 0x1B,
    "INSERT": 0x2D,
    "DELETE": 0x2E,
    "HOME": 0x24,
    "END": 0x23,
    "PGUP": 0x21,
    "PGDN": 0x22,
    "PRINTSCREEN": 0x2C,
    "PAUSE": 0x13,
}


def parse_hotkey(shortcut: str) -> tuple[int, int]:
    """将如 'Ctrl+Alt+Q' 的快捷键字符串解析为 (modifiers, vk_code)。"""
    parts = [p.strip().upper() for p in shortcut.split("+") if p.strip()]
    if not parts:
        raise ValueError("快捷键不能为空")

    modifiers = 0
    key_token: str | None = None

    for part in parts:
        if part in _MODIFIER_MAP:
            modifiers |= _MODIFIER_MAP[part]
        else:
            if key_token is not None:
                raise ValueError(f"快捷键包含多个主键：{shortcut}")
            key_token = part

    if key_token is None:
        raise ValueError(f"快捷键缺少主键：{shortcut}")

    if len(key_token) == 1 and ("A" <= key_token <= "Z" or "0" <= key_token <= "9"):
        vk = ord(key_token)
    elif key_token.startswith("F") and key_token[1:].isdigit():
        num = int(key_token[1:])
        if not 1 <= num <= 24:
            raise ValueError(f"不支持的功能键：{key_token}")
        vk = 0x70 + (num - 1)
    elif key_token in _SPECIAL_VK_MAP:
        vk = _SPECIAL_VK_MAP[key_token]
    else:
        raise ValueError(f"不支持的按键：{key_token}")

    if modifiers == 0 and not (0x70 <= vk <= 0x87):
        raise ValueError("普通按键作为全局快捷键时至少需要配合 Ctrl / Alt / Shift 之一")

    return modifiers, vk


class _WinHotkeyEventFilter(QAbstractNativeEventFilter):
    """拦截 Qt 原生 Windows 消息中的 WM_HOTKEY。"""

    def __init__(self, hotkey_id: int, callback) -> None:
        super().__init__()
        self._hotkey_id = hotkey_id
        self._callback = callback

    def nativeEventFilter(self, event_type, message):  # type: ignore[override]
        if event_type in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            msg = wintypes.MSG.from_address(int(message))
            if msg.message == WM_HOTKEY and int(msg.wParam) == self._hotkey_id:
                self._callback()
                return True, 0
        return False, 0


class GlobalHotkeyManager(QObject):
    """管理单个可动态重绑的 Windows 全局快捷键。"""

    triggered = Signal()

    def __init__(self, app, hotkey_id: int = 0x464F, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._app = app
        self._hotkey_id = hotkey_id
        self._registered = False
        self._current_shortcut = ""
        self._filter = _WinHotkeyEventFilter(hotkey_id, self.triggered.emit)
        self._app.installNativeEventFilter(self._filter)

    @property
    def current_shortcut(self) -> str:
        return self._current_shortcut

    def register(self, shortcut: str) -> tuple[bool, str]:
        """注册或重新绑定全局快捷键，失败时自动恢复旧热键。"""
        if sys.platform != "win32":
            return False, "当前仅支持 Windows 全局快捷键"

        try:
            modifiers, vk = parse_hotkey(shortcut)
        except ValueError as exc:
            return False, str(exc)

        prev_shortcut = self._current_shortcut
        was_registered = self._registered

        if was_registered:
            self.unregister()

        user32 = ctypes.windll.user32
        ok = bool(user32.RegisterHotKey(None, self._hotkey_id, modifiers | MOD_NOREPEAT, vk))
        if ok:
            self._registered = True
            self._current_shortcut = shortcut
            return True, f"已注册全局快捷键 {shortcut}"

        # 绑定失败，尽量恢复旧热键
        if was_registered and prev_shortcut:
            try:
                old_mod, old_vk = parse_hotkey(prev_shortcut)
                if user32.RegisterHotKey(None, self._hotkey_id, old_mod | MOD_NOREPEAT, old_vk):
                    self._registered = True
                    self._current_shortcut = prev_shortcut
            except ValueError:
                pass

        return False, f"快捷键 {shortcut} 注册失败，可能已被其他程序占用"

    def unregister(self) -> None:
        if sys.platform == "win32" and self._registered:
            ctypes.windll.user32.UnregisterHotKey(None, self._hotkey_id)
            self._registered = False

    def cleanup(self) -> None:
        self.unregister()
        if self._app is not None:
            self._app.removeNativeEventFilter(self._filter)
