"""Thin wrappers over the Win32 calls the app needs. Degrades to no-ops elsewhere."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from ctypes import wintypes
from pathlib import Path

IS_WINDOWS = sys.platform == "win32"

FILE_ATTRIBUTE_HIDDEN = 0x2
FILE_ATTRIBUTE_SYSTEM = 0x4
FILE_ATTRIBUTE_REPARSE_POINT = 0x400
FILE_ATTRIBUTE_OFFLINE = 0x1000
FILE_ATTRIBUTE_RECALL_ON_OPEN = 0x40000
FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS = 0x400000
# Files whose bytes live in the cloud: reading them would trigger a download.
CLOUD_ATTRS = FILE_ATTRIBUTE_OFFLINE | FILE_ATTRIBUTE_RECALL_ON_OPEN | FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS

_KNOWN_FOLDER_IDS = {
    "Documents": "{FDD39AD0-238F-46AF-ADB4-6C85480369C7}",
    "Desktop": "{B4BFCC3A-DB2C-424C-B029-7FE99A87C641}",
    "Downloads": "{374DE290-123F-4565-9164-39C4925E467B}",
    "Pictures": "{33E28130-4E1E-4676-835A-98395C3BC3BB}",
    "Music": "{4BD8D571-6D19-48D3-BE97-422220080E43}",
    "Videos": "{18989B1D-99B5-455B-841C-AB7C74E4DDFC}",
}


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]


def fixed_drives() -> list[str]:
    """Roots of all local fixed disks, e.g. ['C:\\\\', 'D:\\\\']."""
    if not IS_WINDOWS:
        return [str(Path.home())]
    k32 = ctypes.windll.kernel32
    mask = k32.GetLogicalDrives()
    out = []
    for i in range(26):
        if mask & (1 << i):
            root = f"{chr(65 + i)}:\\"
            if k32.GetDriveTypeW(root) == 3:  # DRIVE_FIXED
                out.append(root)
    return out


def is_virtual_drive(root: str) -> bool:
    """True for drive letters that are not real disks, such as Google Drive's
    streaming volume. Listing them is fine, but opening a file downloads it."""
    if not IS_WINDOWS:
        return False
    buf = ctypes.create_unicode_buffer(1024)
    if not ctypes.windll.kernel32.QueryDosDeviceW(root[:2], buf, 1024):
        return False
    return not buf.value.lower().startswith(r"\device\harddiskvolume")


def known_folders() -> list[str]:
    """The user's personal folders, honouring OneDrive/relocation redirects."""
    if not IS_WINDOWS:
        return [str(Path.home())]
    out: list[str] = []
    shell32 = ctypes.windll.shell32
    ole32 = ctypes.windll.ole32
    for fid in _KNOWN_FOLDER_IDS.values():
        guid = _GUID()
        if ole32.CLSIDFromString(fid, ctypes.byref(guid)) != 0:
            continue
        ptr = ctypes.c_wchar_p()
        if shell32.SHGetKnownFolderPath(ctypes.byref(guid), 0, None, ctypes.byref(ptr)) == 0:
            if ptr.value and os.path.isdir(ptr.value) and ptr.value not in out:
                out.append(ptr.value)
            ole32.CoTaskMemFree(ptr)
    return out


def on_battery() -> bool:
    if not IS_WINDOWS:
        return False

    class _Status(ctypes.Structure):
        _fields_ = [
            ("ACLineStatus", ctypes.c_ubyte),
            ("BatteryFlag", ctypes.c_ubyte),
            ("BatteryLifePercent", ctypes.c_ubyte),
            ("SystemStatusFlag", ctypes.c_ubyte),
            ("BatteryLifeTime", wintypes.DWORD),
            ("BatteryFullLifeTime", wintypes.DWORD),
        ]

    st = _Status()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st)):
        return False
    return st.ACLineStatus == 0


def fullscreen_app_running() -> bool:
    """True while a game, fullscreen video or presentation owns the screen."""
    if not IS_WINDOWS:
        return False
    state = ctypes.c_int()
    if ctypes.windll.shell32.SHQueryUserNotificationState(ctypes.byref(state)) != 0:
        return False
    # 2 = busy (fullscreen app), 3 = Direct3D fullscreen, 4 = presentation mode
    return state.value in (2, 3, 4)


def lower_process_priority() -> None:
    if IS_WINDOWS:
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)  # BELOW_NORMAL


def open_path(path: str) -> None:
    if IS_WINDOWS:
        os.startfile(path)  # noqa: S606
    else:
        subprocess.Popen(["xdg-open", path])


RUN_PREFIX = "run:"


def split_command(command: str) -> tuple[str, str]:
    """A command line to (program, arguments). The program may be quoted, or unquoted
    with spaces in its path as long as it ends in .exe."""
    command = command.strip()
    if command.startswith('"'):
        end = command.find('"', 1)
        if end > 0:
            return command[1:end], command[end + 1:].strip()
    low = command.lower()
    at = low.find(".exe")
    if at > 0 and (at + 4 == len(command) or command[at + 4] == " "):
        return command[: at + 4], command[at + 4:].strip()
    program, _, args = command.partition(" ")
    return program, args.strip()


def launch(target: str) -> None:
    """Opens a path, link or shell item, or runs a command line given as "run:<command>"
    (how Control Panel tasks are stored)."""
    if not target.startswith(RUN_PREFIX):
        open_path(target)
        return
    command = os.path.expandvars(target[len(RUN_PREFIX):]).strip()
    if command.lower().startswith(("shell:", "ms-settings:", "::")):
        open_path(command)
        return
    program, args = split_command(command)
    if not IS_WINDOWS:
        subprocess.Popen([program, *args.split()])
        return
    # Through the shell rather than CreateProcess, so tasks that need an administrator
    # show the UAC prompt instead of failing.
    shell32 = ctypes.windll.shell32
    shell32.ShellExecuteW.restype = ctypes.c_void_p
    shell32.ShellExecuteW.argtypes = [wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR,
                                      wintypes.LPCWSTR, ctypes.c_int]
    result = shell32.ShellExecuteW(None, None, program, args or None, None, 1) or 0
    if result <= 32:
        raise OSError(f"could not run {program} (code {result})")


def load_resource(module: str, kind: str, number: int) -> bytes | None:
    """The bytes of a resource in a DLL, such as the Control Panel task list in shell32."""
    if not IS_WINDOWS:
        return None
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.LoadLibraryExW.restype = wintypes.HMODULE
    k32.LoadLibraryExW.argtypes = [wintypes.LPCWSTR, wintypes.HANDLE, wintypes.DWORD]
    k32.FindResourceW.restype = wintypes.HRSRC
    k32.FindResourceW.argtypes = [wintypes.HMODULE, ctypes.c_void_p, ctypes.c_wchar_p]
    k32.LoadResource.restype = wintypes.HGLOBAL
    k32.LoadResource.argtypes = [wintypes.HMODULE, wintypes.HRSRC]
    k32.LockResource.restype = ctypes.c_void_p
    k32.LockResource.argtypes = [wintypes.HGLOBAL]
    k32.SizeofResource.restype = wintypes.DWORD
    k32.SizeofResource.argtypes = [wintypes.HMODULE, wintypes.HRSRC]
    k32.FreeLibrary.argtypes = [wintypes.HMODULE]
    # LOAD_LIBRARY_AS_DATAFILE | LOAD_LIBRARY_AS_IMAGE_RESOURCE: nothing runs.
    h = k32.LoadLibraryExW(module, None, 0x2 | 0x20)
    if not h:
        return None
    try:
        res = k32.FindResourceW(h, ctypes.c_void_p(number), kind)
        if not res:
            return None
        data = k32.LockResource(k32.LoadResource(h, res))
        return ctypes.string_at(data, k32.SizeofResource(h, res)) if data else None
    finally:
        k32.FreeLibrary(h)


def indirect_string(ref: str) -> str:
    """Resolves "@shell32.dll,-24067" style references to text in the user's language."""
    if not IS_WINDOWS or not ref.startswith("@"):
        return ref
    buf = ctypes.create_unicode_buffer(2048)
    if ctypes.windll.shlwapi.SHLoadIndirectString(ref, buf, len(buf), None) != 0:
        return ""
    return buf.value


def reveal_in_explorer(path: str) -> None:
    if IS_WINDOWS:
        subprocess.Popen(f'explorer /select,"{path}"')
    else:
        subprocess.Popen(["xdg-open", os.path.dirname(path)])


def apps_use_light_theme() -> bool:
    if not IS_WINDOWS:
        return False
    import winreg

    try:
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
        ) as key:
            return bool(winreg.QueryValueEx(key, "AppsUseLightTheme")[0])
    except OSError:
        return False


_RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
_RUN_NAME = "BetterWindowsSearch"


def autostart_command() -> str:
    return f'"{python_command()[0]}" -m bws app --background'


def autostart_enabled() -> bool:
    if not IS_WINDOWS:
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _RUN_KEY) as key:
            winreg.QueryValueEx(key, _RUN_NAME)
            return True
    except OSError:
        return False


def set_autostart(enable: bool) -> None:
    if not IS_WINDOWS:
        return
    import winreg

    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
        if enable:
            winreg.SetValueEx(key, _RUN_NAME, 0, winreg.REG_SZ, autostart_command())
        else:
            try:
                winreg.DeleteValue(key, _RUN_NAME)
            except OSError:
                pass


# --- global hotkey -----------------------------------------------------------

WM_HOTKEY = 0x0312
_MODS = {"alt": 0x1, "ctrl": 0x2, "control": 0x2, "shift": 0x4, "win": 0x8}
_KEYS = {"space": 0x20, "enter": 0x0D, "tab": 0x09, "esc": 0x1B}


def parse_hotkey(spec: str) -> tuple[int, int] | None:
    """'ctrl+alt+space' -> (modifier mask, virtual key)."""
    mods, vk = 0, 0
    for part in (p.strip().lower() for p in spec.split("+")):
        if part in _MODS:
            mods |= _MODS[part]
        elif part in _KEYS:
            vk = _KEYS[part]
        elif len(part) == 1 and part.isalnum():
            vk = ord(part.upper())
        elif part.startswith("f") and part[1:].isdigit() and 1 <= int(part[1:]) <= 24:
            vk = 0x70 + int(part[1:]) - 1
        else:
            return None
    return (mods, vk) if vk and mods else None


def register_hotkey(hotkey_id: int, spec: str) -> bool:
    """Registers a system-wide hotkey delivered to the calling thread's queue."""
    if not IS_WINDOWS:
        return False
    parsed = parse_hotkey(spec)
    if not parsed:
        return False
    mods, vk = parsed
    return bool(ctypes.windll.user32.RegisterHotKey(None, hotkey_id, mods | 0x4000, vk))  # NOREPEAT


def unregister_hotkey(hotkey_id: int) -> None:
    if IS_WINDOWS:
        ctypes.windll.user32.UnregisterHotKey(None, hotkey_id)


def force_foreground(hwnd: int) -> None:
    """Brings a window to the front even when this process did not get the last
    key press (Windows otherwise only flashes the taskbar)."""
    if not IS_WINDOWS:
        return
    u32, k32 = ctypes.windll.user32, ctypes.windll.kernel32
    u32.GetForegroundWindow.restype = wintypes.HWND
    target = wintypes.HWND(hwnd)
    if u32.SetForegroundWindow(target) and u32.GetForegroundWindow() == hwnd:
        return
    me = k32.GetCurrentThreadId()
    other = u32.GetWindowThreadProcessId(u32.GetForegroundWindow(), None)
    attached = bool(other and other != me and u32.AttachThreadInput(me, other, True))
    try:
        u32.BringWindowToTop(target)
        u32.SetForegroundWindow(target)
    finally:
        if attached:
            u32.AttachThreadInput(me, other, False)
    if u32.GetForegroundWindow() != hwnd:
        # Last resort: a synthetic Alt tap makes this process the last to send input.
        u32.keybd_event(0x12, 0, 0, 0)
        u32.keybd_event(0x12, 0, 2, 0)
        u32.SetForegroundWindow(target)


def is_elevated() -> bool:
    if not IS_WINDOWS:
        return False
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except OSError:
        return False


def run_elevated(exe: str, args: str) -> bool:
    """Starts a program as administrator. Windows asks the user to confirm."""
    if not IS_WINDOWS:
        return False
    shell32 = ctypes.windll.shell32
    shell32.ShellExecuteW.restype = wintypes.HINSTANCE
    rc = shell32.ShellExecuteW(None, "runas", exe, args, None, 0)
    return (rc or 0) > 32


def python_command(windowed: bool = True) -> list[str]:
    """The command that runs this package, e.g. [pythonw.exe, -m, bws]."""
    exe = Path(sys.executable)
    if windowed:
        w = exe.with_name("pythonw.exe")
        exe = w if w.exists() else exe
    else:
        c = exe.with_name("python.exe")
        exe = c if c.exists() else exe
    return [str(exe), "-m", "bws"]


# --- shell icons -------------------------------------------------------------


class _SIZE(ctypes.Structure):
    _fields_ = [("cx", ctypes.c_long), ("cy", ctypes.c_long)]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD), ("biWidth", ctypes.c_long), ("biHeight", ctypes.c_long),
        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", ctypes.c_long), ("biYPelsPerMeter", ctypes.c_long),
        ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD),
    ]


def shell_image(parsing_name: str, size: int = 64) -> tuple[int, int, bytes] | None:
    """The icon Explorer shows for a path or shell item such as `shell:AppsFolder\\<id>`,
    as (width, height, top-down premultiplied BGRA bytes). Call on a COM thread."""
    if not IS_WINDOWS:
        return None
    shell32, gdi32, user32 = ctypes.windll.shell32, ctypes.windll.gdi32, ctypes.windll.user32
    iid = _GUID()
    ctypes.windll.ole32.CLSIDFromString("{BCC18B79-BA16-442F-80C4-8A59C30C463B}", ctypes.byref(iid))
    factory = ctypes.c_void_p()
    shell32.SHCreateItemFromParsingName.argtypes = [
        ctypes.c_wchar_p, ctypes.c_void_p, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)
    ]
    shell32.SHCreateItemFromParsingName.restype = ctypes.c_long
    if shell32.SHCreateItemFromParsingName(parsing_name, None, ctypes.byref(iid), ctypes.byref(factory)) != 0:
        return None
    vtbl = ctypes.cast(factory, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
    release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtbl[2])
    get_image = ctypes.WINFUNCTYPE(
        ctypes.c_long, ctypes.c_void_p, _SIZE, ctypes.c_int, ctypes.POINTER(wintypes.HBITMAP)
    )(vtbl[3])
    hbm = wintypes.HBITMAP()
    try:
        if get_image(factory, _SIZE(size, size), 0x4, ctypes.byref(hbm)) != 0 or not hbm:  # SIIGBF_ICONONLY
            return None
    finally:
        release(factory)
    try:
        info = _BITMAPINFOHEADER()
        info.biSize = ctypes.sizeof(info)
        info.biWidth, info.biHeight = size, -size  # negative height: top row first
        info.biPlanes, info.biBitCount = 1, 32
        buf = ctypes.create_string_buffer(size * size * 4)
        user32.GetDC.restype = wintypes.HDC
        gdi32.GetDIBits.argtypes = [
            wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT, ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT
        ]
        user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
        dc = user32.GetDC(None)
        rows = gdi32.GetDIBits(dc, hbm, 0, size, buf, ctypes.byref(info), 0)
        user32.ReleaseDC(None, dc)
        return (size, size, buf.raw) if rows == size else None
    finally:
        gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
        gdi32.DeleteObject(hbm)
