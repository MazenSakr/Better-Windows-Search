"""Battery, volume and Wi-Fi readings for the status row, straight from Windows.

Each reader returns None when the thing is missing (no battery, no speakers, no Wi-Fi
adapter) or cannot be read, so the window just leaves it out. They take a few
milliseconds, but the window still calls them off its own thread in case a driver is
slow to answer.
"""

from __future__ import annotations

import ctypes
import sys
import uuid
from ctypes import wintypes
from dataclasses import dataclass

IS_WINDOWS = sys.platform == "win32"


@dataclass(frozen=True)
class Battery:
    percent: int
    plugged_in: bool
    charging: bool


@dataclass(frozen=True)
class Volume:
    percent: int
    muted: bool


@dataclass(frozen=True)
class Wifi:
    name: str  # network name, or "" if Windows would not say (location permission)
    signal: int  # 0-100


def battery_from(ac_line: int, flag: int, percent: int) -> Battery | None:
    """GetSystemPowerStatus fields to a Battery; split out so it can be tested."""
    if flag == 255 or flag & 128 or percent > 100:
        return None  # unknown, or no system battery (a desktop)
    return Battery(percent, ac_line == 1, bool(flag & 8))


def battery() -> Battery | None:
    if not IS_WINDOWS:
        return None

    class SYSTEM_POWER_STATUS(ctypes.Structure):
        _fields_ = [
            ("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
            ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
            ("BatteryLifeTime", wintypes.DWORD), ("BatteryFullLifeTime", wintypes.DWORD),
        ]

    st = SYSTEM_POWER_STATUS()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st)):
        return None
    return battery_from(st.ACLineStatus, st.BatteryFlag, st.BatteryLifePercent)


# --- volume, through Core Audio ----------------------------------------------


class GUID(ctypes.Structure):
    _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD), ("Data3", wintypes.WORD),
                ("Data4", ctypes.c_ubyte * 8)]

    @classmethod
    def of(cls, text: str) -> "GUID":
        return cls.from_buffer_copy(uuid.UUID(text).bytes_le)


CLSID_MMDeviceEnumerator = "{BCDE0395-E52F-467C-8E3D-C4579291692E}"
IID_IMMDeviceEnumerator = "{A95664D2-9614-4F35-A746-DE8DB63617E6}"
IID_IAudioEndpointVolume = "{5CDF2C82-841E-4546-9722-0CF74078229A}"
CLSCTX_ALL = 23


def _call(obj: ctypes.c_void_p, index: int, *args, argtypes=()) -> int:
    """Calls method `index` of a COM interface and returns its HRESULT."""
    vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    fn = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(vtable[index])
    return fn(obj, *args)


def _release(obj: ctypes.c_void_p) -> None:
    if obj:
        _call(obj, 2)


def com_init() -> None:
    """Once per thread that calls volume()."""
    if IS_WINDOWS:
        ctypes.windll.ole32.CoInitializeEx(None, 0)  # multithreaded


def volume() -> Volume | None:
    """The default speakers' master volume and mute, as the taskbar shows them."""
    if not IS_WINDOWS:
        return None
    ole32 = ctypes.windll.ole32
    enum, device, endpoint = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    try:
        hr = ole32.CoCreateInstance(ctypes.byref(GUID.of(CLSID_MMDeviceEnumerator)), None, CLSCTX_ALL,
                                    ctypes.byref(GUID.of(IID_IMMDeviceEnumerator)), ctypes.byref(enum))
        if hr < 0:
            return None
        # GetDefaultAudioEndpoint(eRender, eConsole): fails when nothing is plugged in.
        if _call(enum, 4, 0, 0, ctypes.byref(device),
                 argtypes=(ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p))) < 0:
            return None
        if _call(device, 3, ctypes.byref(GUID.of(IID_IAudioEndpointVolume)), CLSCTX_ALL, None, ctypes.byref(endpoint),
                 argtypes=(ctypes.POINTER(GUID), wintypes.DWORD, ctypes.c_void_p,
                           ctypes.POINTER(ctypes.c_void_p))) < 0:
            return None
        level, muted = ctypes.c_float(), wintypes.BOOL()
        if _call(endpoint, 9, ctypes.byref(level), argtypes=(ctypes.POINTER(ctypes.c_float),)) < 0:
            return None
        if _call(endpoint, 15, ctypes.byref(muted), argtypes=(ctypes.POINTER(wintypes.BOOL),)) < 0:
            return None
        return Volume(round(level.value * 100), bool(muted.value))
    finally:
        for obj in (endpoint, device, enum):
            _release(obj)


# --- Wi-Fi, through the WLAN API ----------------------------------------------


class _WLAN_INTERFACE_INFO(ctypes.Structure):
    _fields_ = [("InterfaceGuid", GUID), ("strInterfaceDescription", ctypes.c_wchar * 256), ("isState", wintypes.DWORD)]


class _WLAN_INTERFACE_INFO_LIST(ctypes.Structure):
    _fields_ = [("dwNumberOfItems", wintypes.DWORD), ("dwIndex", wintypes.DWORD),
                ("InterfaceInfo", _WLAN_INTERFACE_INFO * 1)]


class _DOT11_SSID(ctypes.Structure):
    _fields_ = [("uSSIDLength", wintypes.ULONG), ("ucSSID", ctypes.c_ubyte * 32)]


class _WLAN_ASSOCIATION_ATTRIBUTES(ctypes.Structure):
    _fields_ = [("dot11Ssid", _DOT11_SSID), ("dot11BssType", wintypes.DWORD), ("dot11Bssid", ctypes.c_ubyte * 6),
                ("dot11PhyType", wintypes.DWORD), ("uDot11PhyIndex", wintypes.ULONG),
                ("wlanSignalQuality", wintypes.ULONG), ("ulRxRate", wintypes.ULONG), ("ulTxRate", wintypes.ULONG)]


class _WLAN_CONNECTION_ATTRIBUTES(ctypes.Structure):
    _fields_ = [("isState", wintypes.DWORD), ("wlanConnectionMode", wintypes.DWORD),
                ("strProfileName", ctypes.c_wchar * 256), ("wlanAssociationAttributes", _WLAN_ASSOCIATION_ATTRIBUTES)]


class WifiReader:
    """Keeps one WLAN handle open; use from a single thread."""

    CONNECTED = 1
    OPCODE_CURRENT_CONNECTION = 7

    def __init__(self):
        self._api = None
        self._handle = wintypes.HANDLE()
        if not IS_WINDOWS:
            return
        try:
            api = ctypes.WinDLL("wlanapi")
        except OSError:
            return  # no WLAN service on this machine
        negotiated = wintypes.DWORD()
        if api.WlanOpenHandle(2, None, ctypes.byref(negotiated), ctypes.byref(self._handle)) == 0:
            self._api = api

    def read(self) -> Wifi | None:
        """The connected Wi-Fi network, or None if no Wi-Fi adapter is connected."""
        api = self._api
        if api is None:
            return None
        listing = ctypes.POINTER(_WLAN_INTERFACE_INFO_LIST)()
        if api.WlanEnumInterfaces(self._handle, None, ctypes.byref(listing)) != 0:
            return None
        try:
            n = listing.contents.dwNumberOfItems
            infos = ctypes.cast(ctypes.byref(listing.contents.InterfaceInfo), ctypes.POINTER(_WLAN_INTERFACE_INFO))
            for i in range(n):
                if infos[i].isState != self.CONNECTED:
                    continue
                return self._connection(infos[i].InterfaceGuid) or Wifi("", 0)
            return None
        finally:
            api.WlanFreeMemory(listing)

    def _connection(self, guid: GUID) -> Wifi | None:
        api = self._api
        size, data, kind = wintypes.DWORD(), ctypes.c_void_p(), wintypes.DWORD()
        # Windows 11 24H2 refuses this to desktop apps without location access.
        if api.WlanQueryInterface(self._handle, ctypes.byref(guid), self.OPCODE_CURRENT_CONNECTION, None,
                                  ctypes.byref(size), ctypes.byref(data), ctypes.byref(kind)) != 0:
            return None
        try:
            attrs = ctypes.cast(data, ctypes.POINTER(_WLAN_CONNECTION_ATTRIBUTES)).contents
            assoc = attrs.wlanAssociationAttributes
            ssid = bytes(assoc.dot11Ssid.ucSSID[: assoc.dot11Ssid.uSSIDLength]).decode("utf-8", "replace")
            return Wifi(ssid or attrs.strProfileName, int(assoc.wlanSignalQuality))
        finally:
            api.WlanFreeMemory(data)

    def close(self) -> None:
        if self._api is not None:
            self._api.WlanCloseHandle(self._handle, None)
            self._api = None


# --- icons -------------------------------------------------------------------
# Segoe MDL2 Assets (Windows 10) and Segoe Fluent Icons (Windows 11) share these.

_BATTERY = [0xE850, 0xE851, 0xE852, 0xE853, 0xE854, 0xE855, 0xE856, 0xE857, 0xE858, 0xE859, 0xE83F]
_CHARGING = [0xE85A, 0xE85B, 0xE85C, 0xE85D, 0xE85E, 0xE85F, 0xE860, 0xE861, 0xE862, 0xE83E, 0xEA93]
GLYPH_MUTE = chr(0xE74F)
GLYPH_ETHERNET = chr(0xE839)
GLYPH_OFFLINE = chr(0xF384)
GLYPH_NO_INTERNET = chr(0xEB55)


def battery_glyph(b: Battery) -> str:
    table = _CHARGING if b.plugged_in else _BATTERY
    return chr(table[min(10, max(0, round(b.percent / 10)))])


def volume_glyph(v: Volume) -> str:
    if v.muted or v.percent == 0:
        return GLYPH_MUTE
    return chr((0xE993, 0xE994, 0xE995)[min(2, v.percent // 34)])


def wifi_glyph(w: Wifi | None) -> str:
    if w is None or not w.name and not w.signal:
        return chr(0xE701)
    return chr((0xE872, 0xE873, 0xE874, 0xE701)[min(3, w.signal // 25)])
