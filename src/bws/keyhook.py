"""Opens the popup from keys Windows keeps for itself: Win+S, or the Windows key alone.

`RegisterHotKey` cannot claim either, so this uses a low-level keyboard hook. A hook
is called for every key press on the machine and Windows drops it if it answers
slowly, so it runs in its own tiny process (`bws keyhook`) with nothing else
competing for the interpreter. It tells the app to open by printing a line, and
exits when the app closes its end of the pipe.

How the Start menu is kept shut: Windows opens it when the Windows key goes down and
up with nothing in between. Sending a key that means nothing (0xE8, the one
AutoHotkey uses) just before the release makes it look like a shortcut instead.
"""

from __future__ import annotations

import ctypes
import sys
import threading
from ctypes import wintypes

VK_LWIN, VK_RWIN, VK_S, VK_MASK = 0x5B, 0x5C, 0x53, 0xE8
VK_SHIFT, VK_CONTROL, VK_MENU = 0x10, 0x11, 0x12
WM_KEYDOWN, WM_KEYUP, WM_SYSKEYDOWN, WM_SYSKEYUP = 0x100, 0x101, 0x104, 0x105
LLKHF_INJECTED = 0x10

MODES = ("win+s", "win")


class Decision:
    PASS = 0  # let the key through untouched
    SWALLOW = 1  # hide the key from everything else
    FIRE = 2  # open the popup (bit flag)
    MASK = 4  # send the dummy key so the Start menu stays shut (bit flag)


class TapDetector:
    """Pure key-event logic, separate from the Win32 plumbing so it can be tested."""

    def __init__(self, mode: str):
        self.mode = mode
        self.win_down = False
        self.alone = False
        self.s_held = False

    def on_key(self, vk: int, down: bool, other_mods: bool = False, busy: bool = False) -> int:
        """`other_mods`: Ctrl, Shift or Alt is held. `busy`: a fullscreen app is running."""
        if vk in (VK_LWIN, VK_RWIN):
            if down:
                if not self.win_down:
                    self.win_down, self.alone = True, not other_mods
                return Decision.PASS
            fire = self.win_down and self.alone and self.mode == "win" and not busy
            self.win_down = self.alone = False
            return Decision.FIRE | Decision.MASK if fire else Decision.PASS

        if vk == VK_S and self.win_down and not other_mods and not busy:
            if down:
                first = not self.s_held
                self.s_held = True
                self.alone = False
                # Swallow repeats too, or a held S would type into the popup's box.
                return Decision.SWALLOW | (Decision.FIRE | Decision.MASK if first else 0)
            self.s_held = False
            return Decision.SWALLOW
        if vk == VK_S and not down:
            self.s_held = False
        if down and self.win_down:
            self.alone = False  # Win+E, Win+D and friends belong to Windows
        return Decision.PASS


class _KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("vkCode", wintypes.DWORD),
        ("scanCode", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_void_p),
    ]


def run(mode: str, accept_injected: bool = False) -> int:
    """Installs the hook and pumps messages until stdin closes."""
    if mode not in MODES:
        return 2
    from bws import winutil

    u32, k32 = ctypes.windll.user32, ctypes.windll.kernel32
    LRESULT = ctypes.c_ssize_t
    HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)
    u32.CallNextHookEx.argtypes = [wintypes.HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
    u32.CallNextHookEx.restype = LRESULT
    u32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
    u32.SetWindowsHookExW.restype = wintypes.HHOOK
    u32.GetAsyncKeyState.restype = ctypes.c_short
    u32.UnhookWindowsHookEx.argtypes = [wintypes.HHOOK]

    det = TapDetector(mode)
    out = sys.stdout

    def held(vk: int) -> bool:
        return bool(u32.GetAsyncKeyState(vk) & 0x8000)

    def proc(code, wparam, lparam):
        if code == 0:
            kb = ctypes.cast(lparam, ctypes.POINTER(_KBDLLHOOKSTRUCT)).contents
            injected = bool(kb.flags & LLKHF_INJECTED)
            if kb.vkCode != VK_MASK and (accept_injected or not injected):
                down = wparam in (WM_KEYDOWN, WM_SYSKEYDOWN)
                mods = held(VK_SHIFT) or held(VK_CONTROL) or held(VK_MENU)
                # Only ask about fullscreen apps when it can matter; the call is not free.
                relevant = kb.vkCode in (VK_LWIN, VK_RWIN, VK_S) and det.win_down
                busy = relevant and winutil.fullscreen_app_running()
                d = det.on_key(kb.vkCode, down, mods, busy)
                if d & Decision.MASK:
                    u32.keybd_event(VK_MASK, 0, 0, 0)
                    u32.keybd_event(VK_MASK, 0, 2, 0)
                if d & Decision.FIRE:
                    try:
                        out.write("open\n")
                        out.flush()
                    except (OSError, ValueError):
                        u32.PostQuitMessage(0)
                if d & Decision.SWALLOW:
                    return 1
        return u32.CallNextHookEx(None, code, wparam, lparam)

    callback = HOOKPROC(proc)  # must stay referenced for as long as the hook lives
    hook = u32.SetWindowsHookExW(13, callback, None, 0)  # WH_KEYBOARD_LL
    if not hook:
        return 1
    main_thread = k32.GetCurrentThreadId()

    def watch_parent():
        try:
            sys.stdin.buffer.read()  # returns when the app exits or closes the pipe
        except (OSError, ValueError, AttributeError):
            pass
        u32.PostThreadMessageW(main_thread, 0x0012, 0, 0)  # WM_QUIT

    threading.Thread(target=watch_parent, daemon=True).start()
    out.write("ready\n")
    out.flush()
    msg = wintypes.MSG()
    while u32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
        u32.TranslateMessage(ctypes.byref(msg))
        u32.DispatchMessageW(ctypes.byref(msg))
    u32.UnhookWindowsHookEx(hook)
    return 0
