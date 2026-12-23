"""Installed apps, Windows settings pages and Control Panel, so the popup can launch
things too.

Apps come from the shell's own list (the same one the Start menu shows), which covers
classic programs and Store apps alike. Settings pages are a fixed table of
`ms-settings:` links. Control Panel contributes its applets and every task it lists
under "All Tasks", each with the keywords Windows itself searches. All of it is small,
so it is matched in memory on every keystroke.
"""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from bws import winutil

log = logging.getLogger("bws.apps")

APP = "app"
SETTING = "setting"

APPS_FOLDER = "shell:AppsFolder\\"
SETTINGS_APP = APPS_FOLDER + "windows.immersivecontrolpanel_cw5n1h2txyewy!microsoft.windows.immersivecontrolpanel"
REFRESH_SECONDS = 20 * 60

WINDOWS_SETTINGS = "Windows settings"
CONTROL_PANEL = "Control Panel"
CONTROL_PANEL_ITEM = "shell:::{26EE0668-A00A-44D7-9371-BEB064C98683}"  # for its icon
_APPLETS = "shell:::{21EC2020-3AEA-1069-A2DD-08002B30309D}"  # All Control Panel Items
_ALL_TASKS = "shell:::{ED7BA470-8E54-465E-825C-99712043E01C}"  # All Tasks ("God Mode")
# Where shell32 keeps each task's command and keywords.
_TASKS_RESOURCE = (r"%SystemRoot%\System32\shell32.dll", "XML", 21)
_NS_TASKS = "{http://schemas.microsoft.com/windows/tasks/v1}"
_NS_TASKS2 = "{http://schemas.microsoft.com/windows/tasks/v2}"

# Start menu entries nobody means when they type an app's name.
_NOISE = ("uninstall", "readme", "release notes", "license", "documentation", "manual", "website", "help")

# (title, ms-settings page, extra words people type)
SETTINGS: list[tuple[str, str, str]] = [
    ("Display", "display", "screen resolution scale brightness monitor hdr orientation"),
    ("Night light", "nightlight", "blue light warm screen"),
    ("Sound", "sound", "audio volume speakers microphone output input"),
    ("Notifications", "notifications", "alerts do not disturb banners"),
    ("Focus assist", "quiethours", "do not disturb quiet hours"),
    ("Power & sleep", "powersleep", "battery screen off timeout hibernate"),
    ("Battery", "batterysaver", "battery saver usage"),
    ("Storage", "storagesense", "disk space cleanup free up storage sense"),
    ("Multitasking", "multitasking", "snap windows virtual desktops alt tab"),
    ("Clipboard", "clipboard", "clipboard history copy paste"),
    ("Remote Desktop", "remotedesktop", "rdp remote connection"),
    ("About this PC", "about", "system info specs computer name windows version rename"),
    ("Bluetooth & devices", "bluetooth", "pair headphones mouse keyboard devices"),
    ("Printers & scanners", "printers", "printer scanner print"),
    ("Mouse", "mousetouchpad", "pointer speed cursor scroll buttons"),
    ("Touchpad", "devices-touchpad", "gestures trackpad"),
    ("Typing", "typing", "keyboard autocorrect spelling"),
    ("AutoPlay", "autoplay", "usb removable media"),
    ("USB", "usb", "usb devices"),
    ("Network & internet", "network", "connection ethernet status"),
    ("Wi-Fi", "network-wifi", "wifi wireless network password"),
    ("Ethernet", "network-ethernet", "lan wired"),
    ("VPN", "network-vpn", "vpn connection"),
    ("Mobile hotspot", "network-mobilehotspot", "tethering share internet"),
    ("Airplane mode", "network-airplanemode", "flight mode"),
    ("Proxy", "network-proxy", "proxy server"),
    ("Data usage", "datausage", "network usage metered"),
    ("Personalization", "personalization", "appearance look"),
    ("Background", "personalization-background", "wallpaper desktop picture"),
    ("Colors", "colors", "dark mode light mode accent theme colour"),
    ("Lock screen", "lockscreen", "lock screen picture screensaver"),
    ("Themes", "themes", "theme desktop icons"),
    ("Fonts", "fonts", "font install typeface"),
    ("Start menu", "personalization-start", "start tiles pinned"),
    ("Taskbar", "taskbar", "taskbar icons tray"),
    ("Apps & features", "appsfeatures", "installed apps uninstall programs remove software"),
    ("Default apps", "defaultapps", "default browser file associations open with"),
    ("Startup apps", "startupapps", "startup programs autostart boot"),
    ("Optional features", "optionalfeatures", "windows features add feature"),
    ("Your account", "yourinfo", "account profile picture microsoft account"),
    ("Sign-in options", "signinoptions", "password pin fingerprint windows hello"),
    ("Email & accounts", "emailandaccounts", "mail accounts"),
    ("Family & other users", "otherusers", "add user account family"),
    ("Date & time", "dateandtime", "clock time zone timezone"),
    ("Language", "regionlanguage", "language keyboard layout input method"),
    ("Region", "regionformatting", "country format currency date format"),
    ("Speech", "speech", "voice text to speech"),
    ("Game Mode", "gaming-gamemode", "gaming performance"),
    ("Xbox Game Bar", "gaming-gamebar", "game bar record"),
    ("Captures", "gaming-gamedvr", "game dvr screenshots recording"),
    ("Ease of Access", "easeofaccess", "accessibility"),
    ("Text size", "easeofaccess-display", "accessibility make text bigger font size"),
    ("Magnifier", "easeofaccess-magnifier", "zoom accessibility"),
    ("High contrast", "easeofaccess-highcontrast", "contrast themes accessibility"),
    ("Narrator", "easeofaccess-narrator", "screen reader accessibility"),
    ("Mouse pointer", "easeofaccess-mousepointer", "cursor size colour accessibility"),
    ("Privacy", "privacy", "privacy permissions"),
    ("Camera privacy", "privacy-webcam", "camera webcam permission"),
    ("Microphone privacy", "privacy-microphone", "microphone mic permission"),
    ("Location", "privacy-location", "location gps permission"),
    ("Activity history", "privacy-activityhistory", "timeline history"),
    ("Background apps", "privacy-backgroundapps", "apps running in background"),
    ("Windows Update", "windowsupdate", "updates check for updates patch"),
    ("Update history", "windowsupdate-history", "installed updates"),
    ("Windows Security", "windowsdefender", "defender antivirus virus firewall protection"),
    ("Backup", "backup", "file history backup"),
    ("Troubleshoot", "troubleshoot", "fix problems troubleshooter"),
    ("Recovery", "recovery", "reset this pc advanced startup reinstall"),
    ("Activation", "activation", "product key license"),
    ("Find my device", "findmydevice", "lost device"),
    ("For developers", "developers", "developer mode"),
    ("Search settings", "cortana-windowssearch", "windows search indexing"),
    # Pages deeper inside the ones above.
    ("Advanced display settings", "display-advanced", "refresh rate hz monitor resolution"),
    ("Graphics settings", "display-advancedgraphics", "gpu graphics card performance preference hardware accelerated scheduling"),
    ("Sound devices", "sound-devices", "manage audio devices speakers microphone disable"),
    ("App volume and device preferences", "apps-volume", "volume mixer per app output"),
    ("Battery usage by app", "batterysaver-usagedetails", "battery drain apps"),
    ("Where new content is saved", "savelocations", "default save location storage drive"),
    ("Device encryption", "deviceencryption", "bitlocker encrypt"),
    ("Projecting to this PC", "project", "miracast wireless display cast"),
    ("Shared experiences", "crossdevice", "nearby sharing share across devices"),
    ("Pen & Windows Ink", "pen", "stylus pen handwriting"),
    ("Phone", "mobile-devices", "phone link your phone android iphone"),
    ("Connected devices", "connecteddevices", "devices add device"),
    ("Wheel", "wheel", "surface dial"),
    ("Network status", "network-status", "connection status internet ip address"),
    ("Known Wi-Fi networks", "network-wifisettings", "manage known networks forget wifi saved networks"),
    ("Dial-up", "network-dialup", "modem dial up"),
    ("Cellular", "network-cellular", "mobile data sim lte 5g"),
    ("Apps for websites", "appsforwebsites", "open links in apps"),
    ("Offline maps", "maps", "maps download"),
    ("Video playback", "videoplayback", "hdr video streaming"),
    ("Sync your settings", "sync", "backup settings sync"),
    ("Access work or school", "workplace", "work account school organisation organization mdm"),
    ("Dynamic lock", "signinoptions-dynamiclock", "lock when away bluetooth"),
    ("Windows Hello face", "signinoptions-launchfaceenrollment", "face recognition camera sign in"),
    ("Windows Hello fingerprint", "signinoptions-launchfingerprintenrollment", "fingerprint reader sign in"),
    ("Xbox networking", "gaming-xboxnetworking", "nat xbox live"),
    ("Closed captions", "easeofaccess-closedcaptioning", "subtitles captions accessibility"),
    ("Color filters", "easeofaccess-colorfilter", "colour blind grayscale invert accessibility"),
    ("Keyboard accessibility", "easeofaccess-keyboard", "sticky keys filter keys on screen keyboard accessibility"),
    ("Mouse keys", "easeofaccess-mouse", "numeric keypad mouse accessibility"),
    ("Audio accessibility", "easeofaccess-audio", "mono audio visual notifications accessibility"),
    ("Eye control", "easeofaccess-eyecontrol", "eye tracker accessibility"),
    ("Speech recognition", "easeofaccess-speechrecognition", "voice access dictation accessibility"),
    ("Diagnostics & feedback", "privacy-feedback", "telemetry diagnostic data feedback frequency"),
    ("Notifications privacy", "privacy-notifications", "app access notifications permission"),
    ("Contacts privacy", "privacy-contacts", "contacts permission"),
    ("Calendar privacy", "privacy-calendar", "calendar permission"),
    ("Call history privacy", "privacy-callhistory", "phone calls permission"),
    ("Email privacy", "privacy-email", "email permission"),
    ("Radios privacy", "privacy-radios", "bluetooth radio permission"),
    ("App diagnostics privacy", "privacy-appdiagnostics", "diagnostic info permission"),
    ("Documents privacy", "privacy-documents", "documents folder access permission"),
    ("Pictures privacy", "privacy-pictures", "pictures folder access permission"),
    ("Videos privacy", "privacy-videos", "videos folder access permission"),
    ("File system privacy", "privacy-broadfilesystemaccess", "file system access permission"),
    ("Speech privacy", "privacy-speech", "online speech recognition"),
    ("Inking & typing personalization", "privacy-speechtyping", "typing dictionary handwriting"),
    ("Advanced update options", "windowsupdate-options", "active hours pause updates optional updates metered"),
    ("Restart options", "windowsupdate-restartoptions", "schedule restart update"),
    ("Delivery Optimization", "delivery-optimization", "download from other pcs bandwidth"),
    ("Windows Insider Program", "windowsinsider", "insider preview builds beta"),
]


@dataclass(frozen=True)
class Entry:
    name: str
    target: str  # what winutil.launch is given
    kind: str  # APP or SETTING
    words: str = ""  # lowercase extra search words
    place: str = ""  # for settings: WINDOWS_SETTINGS or CONTROL_PANEL


def _is_noise(name: str) -> bool:
    low = name.lower()
    return any(low.startswith(w) or low.endswith(w) for w in _NOISE)


def list_start_apps() -> list[Entry]:
    """Everything the Start menu lists, via the shell (covers Store apps too)."""
    if not winutil.IS_WINDOWS:
        return []
    script = (
        "[Console]::OutputEncoding=[Text.Encoding]::UTF8; "
        "Get-StartApps | ForEach-Object { $_.Name + \"`t\" + $_.AppID }"
    )
    out = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True, timeout=60, creationflags=0x08000000,  # no console window
    ).stdout.decode("utf-8", "replace")
    entries, seen = [], set()
    for line in out.splitlines():
        name, _, app_id = line.strip().partition("\t")
        if not name or not app_id or _is_noise(name) or name.lower() in seen:
            continue
        seen.add(name.lower())
        entries.append(Entry(name, APPS_FOLDER + app_id, APP))
    return entries


def setting_entries() -> list[Entry]:
    return [Entry(title, "ms-settings:" + page, SETTING, words, WINDOWS_SETTINGS) for title, page, words in SETTINGS]


# --- Control Panel -----------------------------------------------------------


def parse_tasks(xml: bytes) -> dict[str, tuple[str, list[str]]]:
    """shell32's task list to {task id: (command line, keyword references)}.

    A task either names a command, or a Control Panel page that control.exe opens.
    """
    out: dict[str, tuple[str, list[str]]] = {}
    for task in ET.fromstring(xml).iter(_NS_TASKS + "task"):
        tid = task.get("id")
        if not tid:
            continue  # a reference inside a category, not a definition
        command = ""
        cmd = task.find(_NS_TASKS + "command")
        page = task.find(_NS_TASKS2 + "controlpanel")
        if cmd is not None and (cmd.text or "").strip():
            command = cmd.text.strip()
        elif page is not None and page.get("name"):
            command = r"%windir%\system32\control.exe /name " + page.get("name")
            if page.get("page"):
                command += " /page " + page.get("page")
        if command:
            keywords = [(k.text or "").strip() for k in task.iter(_NS_TASKS + "keywords")]
            out[tid.upper()] = (command, [k for k in keywords if k])
    return out


def keyword_text(parts: list[str]) -> str:
    """"accomodate;adjust;for;" pieces to one lowercase line of distinct words."""
    seen: dict[str, None] = {}
    for part in parts:
        for w in part.replace(";", " ").lower().split():
            seen.setdefault(w, None)
    return " ".join(seen)


def list_control_panel() -> list[Entry]:
    """Control Panel's applets and its tasks, as this PC shows them, in the user's language.

    The shell decides which tasks apply here (some need a battery, an administrator,
    a feature) and names them; shell32's task list says what each one runs.
    """
    if not winutil.IS_WINDOWS:
        return []

    script = (
        "[Console]::OutputEncoding=[Text.Encoding]::UTF8; $sh = New-Object -ComObject Shell.Application; "
        f"$sh.NameSpace('{_APPLETS}').Items() | ForEach-Object {{ 'A' + \"`t\" + $_.Name + \"`t\" + $_.Path }}; "
        f"$sh.NameSpace('{_ALL_TASKS}').Items() | ForEach-Object {{ 'T' + \"`t\" + $_.Name + \"`t\" + $_.Path }}"
    )
    out = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True, timeout=60, creationflags=0x08000000,
    ).stdout.decode("utf-8", "replace")
    dll, kind, number = _TASKS_RESOURCE
    raw = winutil.load_resource(os.path.expandvars(dll), kind, number)
    tasks = parse_tasks(raw) if raw else {}
    words_cache: dict[str, str] = {}

    def resolve(ref: str) -> str:
        if ref not in words_cache:
            words_cache[ref] = winutil.indirect_string(ref)
        return words_cache[ref]

    entries, seen = [], set()
    for line in out.splitlines():
        what, name, path = (line.strip().split("\t") + ["", ""])[:3]
        if not name or not path or name.lower() in seen:
            continue
        if what == "A":
            entries.append(Entry(name, path, SETTING, "control panel", CONTROL_PANEL))
        elif what == "T":
            task = tasks.get(path.rsplit("\\", 1)[-1].upper())
            if task is None:
                continue  # nothing known to run it with
            command, refs = task
            words = keyword_text([resolve(r) for r in refs])
            entries.append(Entry(name, winutil.RUN_PREFIX + command, SETTING, words, CONTROL_PANEL))
        else:
            continue
        seen.add(name.lower())
    return entries


def match_score(query: str, e: Entry) -> float:
    """How well a typed query matches an entry; 0 means not at all.

    Apps score above files for the same quality of match: in a launcher, typing
    "chr" means Chrome, not chrome-notes.txt.
    """
    q = query.lower().strip()
    if not q:
        return 0.0
    name = e.name.lower()
    words = name.replace("-", " ").replace(".", " ").split()
    squashed = "".join(ch for ch in name if ch.isalnum())
    if name == q or squashed == q:
        s = 1.30
    elif name.startswith(q) or squashed.startswith(q) or any(w.startswith(q) for w in words):
        # A later word counts as much as the first: "chrome" means Google Chrome.
        s = 1.20
    elif len(q) >= 2 and "".join(w[0] for w in words if w).startswith(q):
        s = 1.08  # initials: "vsc" finds Visual Studio Code
    elif all(any(w.startswith(t) for w in words) for t in q.split()):
        s = 1.12
    elif len(q) >= 3 and q in name:
        s = 0.86
    elif len(q) >= 3 and all(any(w.startswith(t) for w in e.words.split() + words) for t in q.split()):
        s = 0.74  # matched a related word, e.g. "wallpaper" for Background
    else:
        return 0.0
    if e.kind == SETTING:
        s -= 0.03
        if e.place == CONTROL_PANEL:
            s -= 0.02  # the Settings page first, when both match as well
    # Shorter names are more likely what was meant.
    return s - min(0.03, 0.001 * len(name))


class Launcher:
    """The list of apps and settings, kept fresh in the background."""

    def __init__(self, data_dir: Path, follow_cache: bool = False):
        """`follow_cache`: never list apps here; pick up the list another process saves.
        The search window does this, since listing takes seconds of Python work."""
        self._cache = data_dir / "apps.json"
        self._control_cache = data_dir / "controlpanel.json"
        self._usage_path = data_dir / "launches.json"
        self._settings = setting_entries()
        self._follow = follow_cache
        self._seen = (self._cache_mtime(), time.monotonic())
        self._apps: list[Entry] = self._load_cache()
        self._control: list[Entry] = self._load_control()
        self._usage: dict[str, int] = self._load_usage()
        self._stop = threading.Event()

    def _cache_mtime(self) -> float:
        try:
            return self._cache.stat().st_mtime + self._control_cache.stat().st_mtime
        except OSError:
            try:
                return self._cache.stat().st_mtime
            except OSError:
                return 0.0

    def _follow_cache(self) -> None:
        mtime, checked = self._seen
        if time.monotonic() - checked < 5:
            return
        now = self._cache_mtime()
        self._seen = (now, time.monotonic())
        if now != mtime:
            self._apps = self._load_cache() or self._apps
            self._control = self._load_control() or self._control

    # -- upkeep ---------------------------------------------------------------

    def _load_cache(self) -> list[Entry]:
        try:
            return [Entry(n, t, APP) for n, t in json.loads(self._cache.read_text(encoding="utf-8"))]
        except (OSError, ValueError, TypeError):
            return []

    def _load_control(self) -> list[Entry]:
        try:
            raw = json.loads(self._control_cache.read_text(encoding="utf-8"))
            return [Entry(n, t, SETTING, w, CONTROL_PANEL) for n, t, w in raw]
        except (OSError, ValueError, TypeError):
            return []

    def _load_usage(self) -> dict[str, int]:
        try:
            raw = json.loads(self._usage_path.read_text(encoding="utf-8"))
            return {str(k): int(v) for k, v in raw.items()}
        except (OSError, ValueError, TypeError, AttributeError):
            return {}

    def refresh(self) -> None:
        try:
            control = list_control_panel()
        except Exception:
            log.exception("could not list Control Panel")
            control = []
        if control:
            # Settings pages win when Control Panel has an item of the same name.
            taken = {e.name.lower() for e in self._settings}
            self._control = [e for e in control if e.name.lower() not in taken]
            try:
                self._control_cache.write_text(
                    json.dumps([[e.name, e.target, e.words] for e in self._control]), encoding="utf-8")
            except OSError:
                pass
        try:
            apps = list_start_apps()
        except Exception:
            log.exception("could not list installed apps")
            return
        if apps:
            self._apps = apps
            try:
                self._cache.write_text(json.dumps([[e.name, e.target] for e in apps]), encoding="utf-8")
            except OSError:
                pass

    def start(self) -> None:
        threading.Thread(target=self._loop, name="bws-apps", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.perf_counter()
            self.refresh()
            log.info("apps: %d listed, %d Control Panel items, in %.1fs", len(self._apps), len(self._control),
                     time.perf_counter() - t0)
            self._stop.wait(REFRESH_SECONDS)

    # -- use ------------------------------------------------------------------

    def record_launch(self, target: str) -> None:
        self._usage[target] = self._usage.get(target, 0) + 1
        try:
            self._usage_path.write_text(json.dumps(self._usage), encoding="utf-8")
        except OSError:
            pass

    def find(self, query: str, kinds: set[str] | None = None, limit: int = 8) -> list[tuple[float, Entry]]:
        if self._follow:
            self._follow_cache()
        pools = []
        if not kinds or APP in kinds:
            pools.append(self._apps)
        if not kinds or SETTING in kinds:
            pools.append(self._settings)
            pools.append(self._control)
        hits = []
        for pool in pools:
            for e in pool:
                s = match_score(query, e)
                if s > 0:
                    # Things you launch often float up among equally good matches.
                    s += min(0.06, 0.02 * math.log2(1 + self._usage.get(e.target, 0)))
                    hits.append((s, e))
        hits.sort(key=lambda h: (-h[0], h[1].name.lower()))
        return hits[:limit]
