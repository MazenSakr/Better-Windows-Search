"""The search popup, tray icon and global hotkey."""

from __future__ import annotations

import ctypes
import getpass
import html
import logging
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes

from PySide6.QtCore import (
    QAbstractListModel,
    QAbstractNativeEventFilter,
    QDateTime,
    QEvent,
    QLocale,
    QFileInfo,
    QModelIndex,
    QObject,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QColor,
    QCursor,
    QFont,
    QFontMetrics,
    QGuiApplication,
    QIcon,
    QImage,
    QImageReader,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtNetwork import QLocalServer, QLocalSocket, QNetworkInformation
from PySide6.QtWidgets import (
    QApplication,
    QFileIconProvider,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QMenu,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from bws import allfiles, sysstatus, winutil
from bws.apps import APP, APPS_FOLDER, CONTROL_PANEL, CONTROL_PANEL_ITEM, SETTING, SETTINGS_APP
from bws.config import Settings
from bws.kinds import AUDIO, CODE, DOC, FOLDER, IMAGE, TEXT, VIDEO
from bws.search import Result, describe, pretty_dir
from bws.web import as_address, web_url

HOTKEY_ID = 0xB05
FALLBACK_HOTKEYS = ["ctrl+alt+space", "win+alt+space", "ctrl+shift+space"]
WIDTH = 900
LIST_WIDTH = 560
MAX_LIST_HEIGHT = 440
THUMB = 320

FILTERS: list[tuple[str, set[str] | None]] = [
    ("All", None),
    ("Apps", {APP, SETTING}),
    ("Documents", {DOC, TEXT}),
    ("Images", {IMAGE}),
    ("Audio", {AUDIO}),
    ("Video", {VIDEO}),
    ("Code", {CODE}),
    ("Folders", {FOLDER}),
]

WHY_LABEL = {"name": "Name", "text": "Inside", "meaning": "Meaning", APP: "App", SETTING: "Setting"}


class StatusChip(QFrame):
    """An icon and a few words in the row above the search bar; a click opens the
    matching settings page."""

    def __init__(self, icon_font: str, target: str, parent=None):
        super().__init__(parent, objectName="chipStatus", cursor=Qt.PointingHandCursor)
        self.target = target
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 3, 8, 3)
        row.setSpacing(6)
        self.glyph = QLabel(objectName="statusGlyph")
        self.glyph.setFont(QFont(icon_font))
        self.text = QLabel(objectName="statusText")
        row.addWidget(self.glyph)
        row.addWidget(self.text)
        self.hide()

    def set(self, glyph: str, text: str, tip: str, warn: bool = False) -> None:
        self.glyph.setText(glyph)
        self.text.setText(text)
        self.setToolTip(tip)
        for w in (self.glyph, self.text):
            if w.property("warn") != warn:
                w.setProperty("warn", warn)
                w.style().unpolish(w)
                w.style().polish(w)
        self.show()
        self.updateGeometry()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.window().hide()
            try:
                winutil.open_path(self.target)
            except OSError:
                pass
        super().mousePressEvent(e)

DARK = dict(
    bg="#1f2126", border="#3a3d45", text="#f2f3f5", dim="#9aa0ab", faint="#6b717c",
    sel="#2f3440", accent="#7aa2ff", chip="#2a2d34", chip_on="#3b4a6b", field="#f2f3f5", warn="#f0b45a",
)
LIGHT = dict(
    bg="#fbfbfc", border="#d5d8de", text="#16181d", dim="#5d6470", faint="#8b919c",
    sel="#e8edf7", accent="#2f5fd0", chip="#eef0f3", chip_on="#d3def7", field="#16181d", warn="#b45309",
)


def human_size(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit in ("B", "KB") else f"{size:.1f} {unit}"
        size /= 1024
    return ""


def human_when(ts: float) -> str:
    days = (time.time() - ts) / 86400
    if days < 1:
        return "today"
    if days < 2:
        return "yesterday"
    if days < 30:
        return f"{int(days)} days ago"
    return time.strftime("%d %b %Y", time.localtime(ts))


def app_icon(accent: str = "#4f7df0") -> QIcon:
    pm = QPixmap(64, 64)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setBrush(QColor(accent))
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(2, 2, 60, 60, 14, 14)
    p.setPen(QPen(QColor("white"), 6, Qt.SolidLine, Qt.RoundCap))
    p.setBrush(Qt.NoBrush)
    p.drawEllipse(15, 15, 24, 24)
    p.drawLine(37, 37, 49, 49)
    p.end()
    return QIcon(pm)


# --- results model -----------------------------------------------------------


class ResultModel(QAbstractListModel):
    def __init__(self):
        super().__init__()
        self.items: list[Result] = []

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.items)

    def data(self, index, role=Qt.DisplayRole):
        if index.isValid() and role == Qt.DisplayRole:
            return self.items[index.row()].name
        return None

    def set_items(self, items: list[Result]) -> None:
        self.beginResetModel()
        self.items = items
        self.endResetModel()


class Thumbs(QObject):
    """Loads image thumbnails off the UI thread."""

    ready = Signal(str, QImage)

    def __init__(self):
        super().__init__()
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="bws-thumb")
        self._cache: dict[str, QPixmap | None] = {}
        self.ready.connect(self._store)
        self.changed = lambda: None

    def get(self, path: str) -> QPixmap | None:
        if path in self._cache:
            return self._cache[path]
        self._cache[path] = None
        if len(self._cache) > 400:
            for k in list(self._cache)[:100]:
                del self._cache[k]
        self._pool.submit(self._load, path)
        return None

    def _load(self, path: str) -> None:
        try:
            reader = QImageReader(path)
            reader.setAutoTransform(True)
            size = reader.size()
            if size.isValid() and max(size.width(), size.height()) > THUMB:
                reader.setScaledSize(size.scaled(THUMB, THUMB, Qt.KeepAspectRatio))
            img = reader.read()
            if not img.isNull():
                self.ready.emit(path, img)
        except Exception:
            pass

    def _store(self, path: str, img: QImage) -> None:
        self._cache[path] = QPixmap.fromImage(img)
        self.changed()


class Icons:
    def __init__(self):
        self._provider = QFileIconProvider()
        self._cache: dict[str, QIcon] = {}

    def _shell(self, item: str) -> QIcon | None:
        """Icon for a shell item that is not a plain file, such as a Store app."""
        try:
            got = winutil.shell_image(item, 64)
        except Exception:
            got = None
        if not got:
            return None
        w, h, data = got
        img = QImage(data, w, h, QImage.Format_ARGB32_Premultiplied).copy()
        return QIcon(QPixmap.fromImage(img))

    def get(self, r: Result) -> QIcon:
        if r.kind in (APP, SETTING):
            if r.kind == APP:
                key = r.path
            elif r.dir == CONTROL_PANEL:
                # An applet has its own icon; a task borrows Control Panel's.
                key = r.path if r.path.startswith("::") else CONTROL_PANEL_ITEM
            else:
                key = SETTINGS_APP
            icon = self._cache.get(key)
            if icon is None:
                shell_name = "shell:" + key if key.startswith("::") else key
                icon = self._cache[key] = self._shell(shell_name) or self._provider.icon(QFileIconProvider.IconType.File)
            return icon
        key = "<folder>" if r.kind == FOLDER else os.path.splitext(r.name)[1].lower()
        if key in (".exe", ".lnk", ".ico", ""):
            key = r.path
        icon = self._cache.get(key)
        if icon is None:
            icon = self._cache[key] = self._provider.icon(QFileInfo(r.path))
        return icon


class RowDelegate(QStyledItemDelegate):
    def __init__(self, view, colors, thumbs: Thumbs, icons: Icons):
        super().__init__(view)
        self.c = colors
        self.thumbs = thumbs
        self.icons = icons
        self.title_font = QFont(view.font())
        self.title_font.setPointSizeF(10.5)
        self.small_font = QFont(view.font())
        self.small_font.setPointSizeF(8.5)

    def sizeHint(self, option, index):
        r: Result = index.model().items[index.row()]
        return QSize(option.rect.width(), 66 if r.snippet else 50)

    def paint(self, painter: QPainter, option, index):
        r: Result = index.model().items[index.row()]
        rect: QRect = option.rect
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        if option.state & QStyle.State_Selected:
            path = QPainterPath()
            path.addRoundedRect(QRectF(rect.adjusted(6, 1, -6, -1)), 8, 8)
            painter.fillPath(path, QColor(self.c["sel"]))

        icon_rect = QRect(rect.left() + 18, rect.top() + 9, 32, 32)
        pm = self.thumbs.get(r.path) if r.kind == IMAGE else None
        if pm:
            scaled = pm.scaled(32, 32, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
            clip = QPainterPath()
            clip.addRoundedRect(QRectF(icon_rect), 5, 5)
            painter.setClipPath(clip)
            painter.drawPixmap(icon_rect, scaled, QRect((scaled.width() - 32) // 2, (scaled.height() - 32) // 2, 32, 32))
            painter.setClipping(False)
        else:
            self.icons.get(r).paint(painter, icon_rect)

        # "why it matched" pill on the right
        painter.setFont(self.small_font)
        fm = QFontMetrics(self.small_font)
        label = WHY_LABEL.get(r.why, r.why)
        where = describe(r)
        if where:
            label = f"{label} · {where}"
        pill_w = fm.horizontalAdvance(label) + 16
        pill = QRect(rect.right() - pill_w - 16, rect.top() + 14, pill_w, 20)
        pp = QPainterPath()
        pp.addRoundedRect(QRectF(pill), 10, 10)
        painter.fillPath(pp, QColor(self.c["chip"]))
        painter.setPen(QColor(self.c["accent"] if r.why == "meaning" else self.c["dim"]))
        painter.drawText(pill, Qt.AlignCenter, label)

        x = icon_rect.right() + 14
        w = pill.left() - x - 10
        painter.setFont(self.title_font)
        painter.setPen(QColor(self.c["text"]))
        tfm = QFontMetrics(self.title_font)
        painter.drawText(QRect(x, rect.top() + 7, w, 20), Qt.AlignVCenter, tfm.elidedText(r.name, Qt.ElideMiddle, w))
        painter.setFont(self.small_font)
        painter.setPen(QColor(self.c["dim"]))
        painter.drawText(
            QRect(x, rect.top() + 27, w, 16), Qt.AlignVCenter, fm.elidedText(pretty_dir(r.dir), Qt.ElideMiddle, w)
        )
        if r.snippet:
            painter.setPen(QColor(self.c["faint"]))
            full = rect.right() - x - 18
            painter.drawText(
                QRect(x, rect.top() + 44, full, 16), Qt.AlignVCenter, fm.elidedText(r.snippet, Qt.ElideRight, full)
            )
        painter.restore()


# --- popup -------------------------------------------------------------------


class Microphone(QObject):
    """Records one spoken query and stops by itself when the speaker does."""

    finished = Signal(object)  # 16 kHz mono samples, or None if nothing was said
    failed = Signal(str)
    _chunk = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._stream = None
        self._chunks: list = []
        self._end = None
        self._chunk.connect(self._on_chunk)  # hops from the audio thread to the UI thread

    @property
    def recording(self) -> bool:
        return self._stream is not None

    def start(self) -> None:
        from bws.voice import RATE, SpeechEnd

        try:
            import sounddevice as sd

            self._chunks = []
            self._end = SpeechEnd()
            self._stream = sd.InputStream(
                samplerate=RATE, channels=1, dtype="float32", blocksize=RATE // 10,
                callback=lambda data, frames, when, status: self._chunk.emit(data[:, 0].copy()),
            )
            self._stream.start()
        except Exception as e:
            self._stream = None
            import logging

            logging.getLogger("bws.ui").warning("microphone: %s", e)
            self.failed.emit("No microphone available")

    def _on_chunk(self, samples) -> None:
        if self._stream is None:
            return
        self._chunks.append(samples)
        if self._end.feed(samples):
            self.stop()

    def stop(self, discard: bool = False) -> None:
        import numpy as np

        stream, self._stream = self._stream, None
        if stream is None:
            return
        try:
            stream.stop()
            stream.close()
        except Exception:
            pass
        heard = self._end.heard and bool(self._chunks)
        audio = np.concatenate(self._chunks) if self._chunks else None
        self._chunks = []
        if not discard:
            self.finished.emit(audio if heard else None)


class Popup(QWidget):
    names_ready = Signal(int, list)
    full_ready = Signal(int, list, bool)
    settled = Signal(int)  # a search ended without sending final results
    system_ready = Signal(object, object, object)  # battery, volume, wifi
    voice_ready = Signal(str, str)

    def __init__(self, engine):
        super().__init__(None, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.engine = engine
        self.c = LIGHT if winutil.apps_use_light_theme() else DARK
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setWindowTitle("Better Windows Search")
        self._gen = 0
        self._kinds: set[str] | None = None
        self._quick = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bws-names")
        self._deep = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bws-search")
        # Waits on the engine process for meaning matches, so the next query's fast
        # matches never queue behind it.
        self._remote = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bws-meaning")
        self._shown_at = 0.0
        # Whether the results on screen are the last ones for what is typed, and which
        # search an early Enter is waiting on (see _press_enter).
        self._settled = True
        self._enter_gen = -1
        self.thumbs = Thumbs()
        self.icons = Icons()

        self.mic = Microphone(self)
        self.mic.finished.connect(self._voice_recorded)
        self.mic.failed.connect(self._voice_failed)
        self._speech = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bws-voice")
        # Battery, volume and Wi-Fi are read here, never on the window's thread.
        self._sys = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bws-system", initializer=sysstatus.com_init)
        self._sys_busy = False
        self._wifi_reader = None
        self._net = None
        self._last_wifi = None
        self._build()
        self.voice_ready.connect(self._voice_done)
        self.names_ready.connect(self._on_names)
        self.full_ready.connect(self._on_full)
        self.settled.connect(self._on_settled)
        self._enter_timer = QTimer(self, singleShot=True, interval=4000)
        self._enter_timer.timeout.connect(self._resolve_enter)
        self._debounce = QTimer(self, singleShot=True, interval=140)
        self._debounce.timeout.connect(self._run_full)
        self._clock_timer = QTimer(self, singleShot=True)
        self._clock_timer.timeout.connect(self._tick_clock)
        self._status_timer = QTimer(self, interval=1500)
        self._status_timer.timeout.connect(self._refresh_status)
        self.thumbs.changed = self._thumb_arrived
        QGuiApplication.instance().applicationStateChanged.connect(self._app_state)

    # -- construction ---------------------------------------------------------

    def _build(self) -> None:
        c = self.c
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 16, 24, 32)
        self.card = QFrame(objectName="card")
        outer.addWidget(self.card)
        shadow = QGraphicsDropShadowEffect(self.card, blurRadius=40, xOffset=0, yOffset=10)
        shadow.setColor(QColor(0, 0, 0, 110))
        self.card.setGraphicsEffect(shadow)

        col = QVBoxLayout(self.card)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)

        # The time and date, the way the taskbar clock would show them.
        clock = QHBoxLayout()
        clock.setContentsMargins(20, 14, 20, 0)
        clock.setSpacing(10)
        self.clock_time = QLabel(objectName="clockTime")
        self.clock_date = QLabel(objectName="clockDate")
        clock.addWidget(self.clock_time, 0, Qt.AlignBaseline)
        clock.addWidget(self.clock_date, 0, Qt.AlignBaseline)
        clock.addStretch(1)
        icon_font = "Segoe Fluent Icons" if "Segoe Fluent Icons" in _families() else "Segoe MDL2 Assets"
        self.net_chip = StatusChip(icon_font, "ms-settings:network-status")
        self.sound_chip = StatusChip(icon_font, "ms-settings:sound")
        self.battery_chip = StatusChip(icon_font, "ms-settings:batterysaver")
        for chip in (self.net_chip, self.sound_chip, self.battery_chip):
            clock.addWidget(chip, 0, Qt.AlignVCenter)
        col.addLayout(clock)
        self._tick_clock()
        if self.engine.s.show_system_status:
            self._watch_network()

        self.input = QLineEdit(objectName="input", placeholderText="Search apps and files by name, contents or meaning")
        self.input.setClearButtonEnabled(True)
        self.input.textChanged.connect(self._on_text)
        self.input.installEventFilter(self)
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 14, 0)
        top.setSpacing(0)
        top.addWidget(self.input, 1)
        self.mic_button = QPushButton("\U0001F399", objectName="mic", checkable=True, focusPolicy=Qt.NoFocus,
                                      cursor=Qt.PointingHandCursor, toolTip="Say what you are looking for (Ctrl+M)")
        self.mic_button.clicked.connect(lambda _=False: self.toggle_voice())
        self.mic_button.setVisible(self.engine.voice is not None)
        top.addWidget(self.mic_button)
        col.addLayout(top)

        chips = QHBoxLayout()
        chips.setContentsMargins(18, 0, 18, 10)
        chips.setSpacing(6)
        self.chips: list[QPushButton] = []
        for i, (label, _) in enumerate(FILTERS):
            b = QPushButton(label, objectName="chip", checkable=True, focusPolicy=Qt.NoFocus, cursor=Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, i=i: self._set_filter(i))
            chips.addWidget(b)
            self.chips.append(b)
        chips.addStretch(1)
        self.chips[0].setChecked(True)
        self._filter_index = 0
        col.addLayout(chips)

        self.body = QFrame(objectName="body")
        body = QHBoxLayout(self.body)
        body.setContentsMargins(0, 6, 0, 6)
        body.setSpacing(0)
        self.model = ResultModel()
        self.list = QListView(objectName="list", focusPolicy=Qt.NoFocus)
        self.list.setModel(self.model)
        self.list.setItemDelegate(RowDelegate(self.list, c, self.thumbs, self.icons))
        self.list.setVerticalScrollMode(QListView.ScrollPerPixel)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.setFixedWidth(LIST_WIDTH)
        self.list.setMouseTracking(True)
        self.list.clicked.connect(lambda _: self._open())
        self.list.selectionModel().currentChanged.connect(lambda *_: self._update_preview())
        body.addWidget(self.list)

        self.preview = QFrame(objectName="preview")
        pv = QVBoxLayout(self.preview)
        pv.setContentsMargins(18, 10, 18, 10)
        pv.setSpacing(8)
        self.pv_image = QLabel(alignment=Qt.AlignCenter)
        self.pv_image.setMinimumHeight(150)
        self.pv_title = QLabel(objectName="pvTitle", wordWrap=True)
        self.pv_meta = QLabel(objectName="pvMeta", wordWrap=True)
        self.pv_snippet = QLabel(objectName="pvSnippet", wordWrap=True, alignment=Qt.AlignTop | Qt.AlignLeft)
        self.pv_snippet.setTextFormat(Qt.PlainText)
        pv.addWidget(self.pv_image)
        pv.addWidget(self.pv_title)
        pv.addWidget(self.pv_meta)
        pv.addWidget(self.pv_snippet, 1)
        body.addWidget(self.preview, 1)
        col.addWidget(self.body)

        self.empty = QLabel(objectName="empty", alignment=Qt.AlignCenter, wordWrap=True)
        self.empty.setTextFormat(Qt.RichText)
        self.empty.linkActivated.connect(lambda _: self._search_web())
        col.addWidget(self.empty)

        foot = QHBoxLayout()
        foot.setContentsMargins(18, 8, 18, 10)
        self.status = QLabel(objectName="foot")
        self.hints = QLabel("↵ open    Ctrl+↵ show in folder    Shift+↵ web    Ctrl+C copy path    Tab filter    Ctrl+M speak",
                            objectName="foot")
        foot.addWidget(self.status, 1)
        foot.addWidget(self.hints)
        self.footer = QFrame(objectName="footer")
        self.footer.setLayout(foot)
        col.addWidget(self.footer)

        self.setStyleSheet(
            f"""
            #card {{ background: {c['bg']}; border: 1px solid {c['border']}; border-radius: 14px; }}
            #input {{ background: transparent; border: none; color: {c['field']}; font-size: 20px;
                      padding: 6px 20px 12px 20px; selection-background-color: {c['accent']}; }}
            #clockTime {{ color: {c['text']}; font-size: 15px; font-weight: 600; }}
            #clockDate {{ color: {c['dim']}; font-size: 13px; }}
            #chipStatus {{ border-radius: 11px; }}
            #chipStatus:hover {{ background: {c['chip']}; }}
            #statusGlyph {{ color: {c['dim']}; font-size: 14px; }}
            #statusText {{ color: {c['dim']}; font-size: 12px; }}
            #statusGlyph[warn="true"], #statusText[warn="true"] {{ color: {c['warn']}; }}
            #chip {{ background: {c['chip']}; color: {c['dim']}; border: none; border-radius: 11px;
                     padding: 4px 12px; font-size: 12px; }}
            #chip:checked {{ background: {c['chip_on']}; color: {c['text']}; }}
            #mic {{ background: transparent; border: none; border-radius: 16px; font-size: 16px;
                    min-width: 32px; max-width: 32px; min-height: 32px; max-height: 32px; color: {c['dim']}; }}
            #mic:hover {{ background: {c['chip']}; }}
            #mic:checked {{ background: {c['accent']}; }}
            #body {{ border-top: 1px solid {c['border']}; }}
            #list {{ background: transparent; border: none; outline: none; }}
            #preview {{ border-left: 1px solid {c['border']}; }}
            #pvTitle {{ color: {c['text']}; font-size: 14px; font-weight: 600; }}
            #pvMeta {{ color: {c['dim']}; font-size: 12px; }}
            #pvSnippet {{ color: {c['dim']}; font-size: 12px; }}
            #empty {{ color: {c['dim']}; font-size: 13px; padding: 26px 40px; border-top: 1px solid {c['border']}; }}
            #footer {{ border-top: 1px solid {c['border']}; }}
            #foot {{ color: {c['faint']}; font-size: 11px; }}
            QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px; }}
            QScrollBar::handle:vertical {{ background: {c['border']}; border-radius: 3px; min-height: 30px; }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
            """
        )
        self.setFixedWidth(WIDTH + 48)
        self._layout_for([])

    # -- show / hide ----------------------------------------------------------

    def toggle(self) -> None:
        if self.isVisible() and self.isActiveWindow():
            self.hide()
        else:
            self.summon()

    def summon(self) -> None:
        screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        geo = screen.availableGeometry()
        self.move(geo.center().x() - self.width() // 2, geo.top() + int(geo.height() * 0.16))
        self._shown_at = time.monotonic()
        self.show()
        self.raise_()
        self.activateWindow()
        winutil.force_foreground(int(self.winId()))
        self.input.setFocus()
        self.input.selectAll()
        self._refresh_status()
        self._status_timer.start()
        self._tick_clock()

    def _tick_clock(self) -> None:
        now = QDateTime.currentDateTime()
        loc = QLocale.system()
        self.clock_time.setText(loc.toString(now.time(), QLocale.ShortFormat))
        self.clock_date.setText(loc.toString(now.date(), QLocale.LongFormat))
        if self.isVisible():
            # Wake just after the next minute starts, so the clock is never a minute behind.
            self._clock_timer.start(60_000 - now.time().second() * 1000 - now.time().msec() + 50)

    def hideEvent(self, e):
        self._stop_voice(discard=True)
        self._status_timer.stop()
        self._clock_timer.stop()
        self._enter_gen = -1
        self._enter_timer.stop()
        super().hideEvent(e)

    def _app_state(self, state) -> None:
        # Clicking anywhere else dismisses the popup, like any launcher.
        if state == Qt.ApplicationInactive and self.isVisible() and time.monotonic() - self._shown_at > 0.4:
            self.hide()

    # -- searching ------------------------------------------------------------

    def _set_filter(self, i: int) -> None:
        self._filter_index = i % len(FILTERS)
        for j, b in enumerate(self.chips):
            b.setChecked(j == self._filter_index)
        self._kinds = FILTERS[self._filter_index][1]
        self._on_text(self.input.text())

    def _on_text(self, text: str) -> None:
        self._gen += 1
        self._settled = False
        gen, kinds = self._gen, self._kinds
        text = text.strip()
        if not text:
            self._debounce.stop()
            self._show([])
            return
        self._quick.submit(self._do_names, gen, text, kinds)
        self._debounce.start()

    def _do_names(self, gen: int, text: str, kinds) -> None:
        if gen != self._gen:
            return
        try:
            self.names_ready.emit(gen, self.engine.names(text, kinds))
        except Exception:
            pass

    def _run_full(self) -> None:
        self._deep.submit(self._do_full, self._gen, self.input.text().strip(), self._kinds)

    def _do_full(self, gen: int, text: str, kinds) -> None:
        """Name and in-document matches first, read in this process; meaning matches
        join them when the engine process sends them."""
        if gen != self._gen or not text:
            return
        try:
            q, local = self.engine.local(text, kinds)
            if not q.tokens:
                self.settled.emit(gen)
                return
            waiting = self.engine.engine_ready
            self.full_ready.emit(gen, self.engine.merge(q, local, []), not waiting)
            if waiting:
                self._remote.submit(self._do_meaning, gen, text, kinds, q, local)
        except Exception:
            logging.getLogger("bws.ui").exception("search failed")
            self.settled.emit(gen)

    def _do_meaning(self, gen: int, text: str, kinds, q, local: list) -> None:
        if gen != self._gen:
            return
        try:
            more = self.engine.deep(text, kinds)
        except Exception:
            logging.getLogger("bws.ui").exception("meaning search failed")
            more = None
        if gen != self._gen:
            return
        if more is None:
            self.full_ready.emit(gen, self.engine.merge(q, local, []), True)
            return
        meaning, unindexed = more
        self.full_ready.emit(gen, self.engine.merge(q, local + [meaning], unindexed), True)

    def _on_names(self, gen: int, results: list) -> None:
        # Never let late name matches replace the final results for the same search.
        if gen == self._gen and not self._settled and (results or not self.model.items):
            self._show(results, final=False)

    def _on_full(self, gen: int, results: list, final: bool) -> None:
        if gen == self._gen and (results or final or not self.model.items):
            self._show(results, final)

    def _on_settled(self, gen: int) -> None:
        if gen != self._gen:
            return
        self._settled = True
        if not self.model.items:
            self._layout_for([], True)
        self._resolve_enter()

    def _show(self, results: list[Result], final: bool = True) -> None:
        keep = None
        cur = self.list.currentIndex()
        if cur.isValid() and cur.row() > 0 and cur.row() < len(self.model.items):
            keep = self.model.items[cur.row()].file_id  # the user has moved: don't yank the selection
        self.model.set_items(results)
        self._layout_for(results, final)
        if results:
            row = next((i for i, r in enumerate(results) if r.file_id == keep), 0) if keep else 0
            self.list.setCurrentIndex(self.model.index(row))
        self._update_preview()
        self._settled = final
        if final:
            self._resolve_enter()

    def _layout_for(self, results: list[Result], final: bool = True) -> None:
        has = bool(results)
        typed = bool(self.input.text().strip())
        self.body.setVisible(has)
        self.hints.setVisible(has)
        if has:
            height = sum(66 if r.snippet else 50 for r in results) + 14
            self.list.setFixedHeight(min(MAX_LIST_HEIGHT, max(height, 260)))
            self.empty.hide()
        else:
            if typed and final:
                st = self.engine.status()
                more = " Still indexing, so more may turn up soon." if st.busy else ""
                self.empty.setText(f"Nothing found on this PC.{more}{self._web_offer()}")
                self.empty.show()
            elif not typed:
                self.empty.setText(
                    "Try a filename, a phrase from a document, or a description like<br>"
                    "“photo of a dog on the beach” or “invoice from the plumber”."
                )
                self.empty.show()
        self.adjustSize()

    def _web_offer(self) -> str:
        """The line under "Nothing found" saying what Enter will do, as rich text."""
        text = " ".join(self.input.text().split())
        if not web_url(text, self.engine.s.web_search):
            return ""
        shown = text if len(text) <= 60 else text[:57] + "…"
        link = (f'<a href="web" style="color:{self.c["accent"]}; text-decoration:none">'
                f"{html.escape(shown)}</a>")
        if as_address(text):
            return f"<br>Press ↵ to open {link} in your browser."
        return f"<br>Press ↵ to search the web for “{link}”."

    def _thumb_arrived(self) -> None:
        self.list.viewport().update()
        self._update_preview()

    def _current(self) -> Result | None:
        idx = self.list.currentIndex()
        return self.model.items[idx.row()] if idx.isValid() and idx.row() < len(self.model.items) else None

    def _update_preview(self) -> None:
        r = self._current()
        if r is None:
            return
        pm = self.thumbs.get(r.path) if r.kind == IMAGE else None
        if pm:
            self.pv_image.setPixmap(pm.scaled(280, 200, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            self.pv_image.setPixmap(self.icons.get(r).pixmap(72, 72))
        self.pv_title.setText(r.name)
        meta = [pretty_dir(r.dir)]
        if r.kind not in (FOLDER, APP, SETTING):
            meta.append(f"{human_size(r.size)} · modified {human_when(r.mtime)}")
        where = describe(r)
        if where:
            meta.append(f"Best match {where}")
        self.pv_meta.setText("\n".join(meta))
        self.pv_snippet.setText(r.snippet)

    def _refresh_status(self) -> None:
        self._refresh_system()
        try:
            st = self.engine.status()
        except Exception:
            return
        text = st.text
        if self.engine.query_model_error:
            text += " · meaning search unavailable (see bws.log)"
        elif not self.engine.semantic_ready:
            text += " · loading model"
        self.status.setText(text)

    # -- battery, sound and network -------------------------------------------

    def _watch_network(self) -> None:
        """Windows tells Qt when the connection changes, so this costs nothing."""
        try:
            if QNetworkInformation.loadDefaultBackend():
                self._net = QNetworkInformation.instance()
                self._net.reachabilityChanged.connect(lambda *_: self._show_network())
                self._net.transportMediumChanged.connect(lambda *_: self._show_network())
        except Exception:
            logging.getLogger("bws.ui").exception("network status unavailable")
        self.system_ready.connect(self._on_system)

    def _refresh_system(self) -> None:
        if not self.engine.s.show_system_status or self._sys_busy:
            return
        self._sys_busy = True
        self._sys.submit(self._read_system)

    def _read_system(self) -> None:
        bat = vol = wifi = None
        try:
            bat = sysstatus.battery()
            vol = sysstatus.volume()
            if self._net is not None and self._net.transportMedium() == QNetworkInformation.TransportMedium.WiFi:
                if self._wifi_reader is None:
                    self._wifi_reader = sysstatus.WifiReader()
                wifi = self._wifi_reader.read()
        except Exception:
            logging.getLogger("bws.ui").exception("reading battery, volume or Wi-Fi failed")
        finally:
            self.system_ready.emit(bat, vol, wifi)

    def _on_system(self, bat, vol, wifi) -> None:
        self._sys_busy = False
        if bat is None:
            self.battery_chip.hide()
        else:
            state = "charging" if bat.charging else "plugged in" if bat.plugged_in else ""
            text = f"{bat.percent}%" + (f" · {state}" if state else "")
            tip = f"Battery {bat.percent}%" + (f", {state}" if state else ", on battery")
            self.battery_chip.set(sysstatus.battery_glyph(bat), text, tip, warn=bat.percent <= 15 and not bat.plugged_in)
        if vol is None:
            self.sound_chip.hide()
        else:
            text = "Muted" if vol.muted else f"{vol.percent}%"
            self.sound_chip.set(sysstatus.volume_glyph(vol), text, f"Volume {vol.percent}%" + (", muted" if vol.muted else ""))
        self._last_wifi = wifi
        self._show_network()
        self.card.layout().activate()

    def _show_network(self) -> None:
        net = self._net
        if net is None:
            self.net_chip.hide()
            return
        R, M = QNetworkInformation.Reachability, QNetworkInformation.TransportMedium
        reach, medium = net.reachability(), net.transportMedium()
        if reach == R.Unknown:
            self.net_chip.hide()
            return
        if reach == R.Disconnected:
            self.net_chip.set(sysstatus.GLYPH_OFFLINE, "Offline", "Not connected to a network", warn=True)
            return
        if medium == M.WiFi:
            w = self._last_wifi
            glyph, name = sysstatus.wifi_glyph(w), (w.name if w and w.name else "Wi-Fi")
            tip = f"Wi-Fi: {name}" + (f", signal {w.signal}%" if w and w.signal else "")
        elif medium == M.Ethernet:
            glyph, name, tip = sysstatus.GLYPH_ETHERNET, "Ethernet", "Wired connection"
        else:
            label = {M.Cellular: "Mobile data", M.Bluetooth: "Bluetooth"}.get(medium, "Connected")
            glyph, name, tip = chr(0xE774), label, label
        if reach != R.Online:
            glyph = sysstatus.GLYPH_NO_INTERNET if medium == M.Ethernet else glyph
            self.net_chip.set(glyph, f"{name} · no internet", f"{tip}, no internet access", warn=True)
            return
        self.net_chip.set(glyph, name, tip)

    # -- voice ----------------------------------------------------------------

    PLACEHOLDER = "Search apps and files by name, contents or meaning"

    def toggle_voice(self) -> None:
        if self.engine.voice is None:
            return
        if self.mic.recording:
            self.mic.stop()  # stop early and use what was said so far
            return
        self.input.clear()
        self.input.setPlaceholderText("Listening…")
        self.mic_button.setChecked(True)
        self.mic.start()
        # Loading takes a few seconds the first time; do it while the user is talking.
        self._speech.submit(self._warm_voice)

    def _warm_voice(self) -> None:
        try:
            self.engine.voice.load()
        except Exception:
            pass  # reported when the recording is transcribed

    def _stop_voice(self, discard: bool = False) -> None:
        if self.mic.recording:
            self.mic.stop(discard=discard)
        self.mic_button.setChecked(False)
        self.input.setPlaceholderText(self.PLACEHOLDER)

    def _voice_failed(self, why: str) -> None:
        self._stop_voice(discard=True)
        self.status.setText(why)

    def _voice_recorded(self, audio) -> None:
        self.mic_button.setChecked(False)
        if audio is None:
            self.input.setPlaceholderText(self.PLACEHOLDER)
            self.status.setText("Did not hear anything")
            return
        first = not self.engine.voice.loaded
        self.input.setPlaceholderText("Getting the speech model ready (downloaded on first use)…" if first else "Transcribing…")
        self._speech.submit(self._transcribe, audio)

    def _transcribe(self, audio) -> None:
        try:
            text, _lang = self.engine.voice.transcribe(audio)
            self.voice_ready.emit(text, "")
        except Exception as e:
            logging.getLogger("bws.ui").exception("voice search failed")
            self.voice_ready.emit("", f"Voice search failed: {type(e).__name__}")

    def _voice_done(self, text: str, error: str) -> None:
        self.input.setPlaceholderText(self.PLACEHOLDER)
        if error or not text:
            self.status.setText(error or "Did not catch that")
            return
        self.input.setText(text.rstrip(".!?؟。 "))  # typing it triggers the search

    # -- actions --------------------------------------------------------------

    def _open(self, reveal: bool = False) -> None:
        r = self._current()
        if not r:
            return
        self.hide()
        if r.kind in (APP, SETTING):
            if self.engine.launcher:
                self.engine.launcher.record_launch(r.path)
            exe = r.path[len(APPS_FOLDER):] if r.path.startswith(APPS_FOLDER) else ""
            try:
                if reveal and os.path.isfile(exe):
                    winutil.reveal_in_explorer(exe)
                else:
                    winutil.launch(r.path)
            except OSError:
                self.status.setText("Could not open that")
            return
        try:
            if reveal:
                winutil.reveal_in_explorer(r.path)
            else:
                winutil.open_path(r.path)
        except OSError:
            winutil.reveal_in_explorer(r.path)

    def _search_web(self) -> None:
        url = web_url(self.input.text(), self.engine.s.web_search)
        if not url:
            return
        self._enter_gen = -1
        self.hide()
        try:
            winutil.open_path(url)  # the default browser
        except OSError:
            logging.getLogger("bws.ui").exception("could not open %s", url)

    def _press_enter(self, reveal: bool) -> None:
        """Open the selected result. With nothing to open, search the web instead; if
        the search for what is typed has not finished yet, wait for it first so a
        quick Enter does not skip a match that was about to arrive."""
        if self._current() is not None:
            self._open(reveal)
        elif not reveal and self.input.text().strip():
            if self._settled:
                self._search_web()
            else:
                self._enter_gen = self._gen
                self._enter_timer.start()

    def _resolve_enter(self) -> None:
        if self._enter_gen != self._gen:
            return
        self._enter_gen = -1
        self._enter_timer.stop()
        self._settled = True  # stop waiting, even if the timer got here first
        self._press_enter(reveal=False)

    def _move(self, delta: int) -> None:
        n = len(self.model.items)
        if n:
            row = (self.list.currentIndex().row() + delta) % n
            self.list.setCurrentIndex(self.model.index(row))
            self.list.scrollTo(self.model.index(row))

    def eventFilter(self, obj, event):
        if obj is self.input and event.type() == QEvent.KeyPress:
            key, mods = event.key(), event.modifiers()
            if key == Qt.Key_M and mods & Qt.ControlModifier:
                self.toggle_voice()
                return True
            if key == Qt.Key_Escape and self.mic.recording:
                self._stop_voice(discard=True)
                return True
            if key == Qt.Key_Escape:
                if self.input.text():
                    self.input.clear()
                else:
                    self.hide()
                return True
            if key in (Qt.Key_Down, Qt.Key_Up):
                self._move(1 if key == Qt.Key_Down else -1)
                return True
            if key in (Qt.Key_PageDown, Qt.Key_PageUp):
                self._move(6 if key == Qt.Key_PageDown else -6)
                return True
            if key in (Qt.Key_Return, Qt.Key_Enter):
                if mods & Qt.ShiftModifier:
                    self._search_web()
                else:
                    self._press_enter(reveal=bool(mods & Qt.ControlModifier))
                return True
            if key == Qt.Key_Tab or key == Qt.Key_Backtab:
                self._set_filter(self._filter_index + (-1 if key == Qt.Key_Backtab else 1))
                return True
            if key == Qt.Key_C and mods & Qt.ControlModifier and not self.input.hasSelectedText():
                r = self._current()
                if r:
                    QGuiApplication.clipboard().setText(r.path)
                    self.status.setText("Path copied")
                return True
        return super().eventFilter(obj, event)


# --- hotkey, tray, app -------------------------------------------------------


class HotkeyFilter(QAbstractNativeEventFilter):
    def __init__(self, callback):
        super().__init__()
        self._cb = callback

    def nativeEventFilter(self, event_type, message):
        if event_type == b"windows_generic_MSG":
            msg = wintypes.MSG.from_address(int(message))
            if msg.message == winutil.WM_HOTKEY and msg.wParam == HOTKEY_ID:
                self._cb()
                return True, 0
        return False, 0


def _register_hotkey(preferred: str) -> str | None:
    for spec in [preferred] + [h for h in FALLBACK_HOTKEYS if h != preferred]:
        if winutil.register_hotkey(HOTKEY_ID, spec):
            return spec
    return None


def pretty_hotkey(spec: str) -> str:
    return "+".join(p.capitalize() for p in spec.split("+"))


class Tray(QSystemTrayIcon):
    def __init__(self, engine, popup: Popup, hotkey: str | None, app: QApplication):
        super().__init__(app_icon(), app)
        self.engine = engine
        self.popup = popup
        self.hotkey = hotkey
        menu = QMenu()
        label = f"Search\t{pretty_hotkey(hotkey)}" if hotkey else "Search"
        menu.addAction(label, popup.summon)
        menu.addSeparator()
        self.status_action = menu.addAction("Starting…")
        self.status_action.setEnabled(False)
        self.pause_action = QAction("Pause indexing", menu, checkable=True)
        self.pause_action.toggled.connect(engine.set_paused)
        menu.addAction(self.pause_action)
        menu.addAction("Rescan now", engine.rescan)
        menu.addSeparator()
        keys = menu.addMenu("Open search with")
        self._key_actions = {}
        for value, text in (
            ("", f"{pretty_hotkey(hotkey)} only" if hotkey else "Tray icon only"),
            ("win+s", "Also Win+S"),
            ("win", "Also the Windows key (and Win+S)"),
        ):
            act = QAction(text, keys, checkable=True)
            act.setChecked(engine.s.takeover == value)
            act.triggered.connect(lambda _=False, v=value: self._set_takeover(v))
            keys.addAction(act)
            self._key_actions[value] = act
        self.fast_action = QAction("Read file names as administrator (faster)", menu, checkable=True)
        self.fast_action.setChecked(allfiles.task_installed())
        self.fast_action.triggered.connect(self._set_fast_names)
        self.fast_action.setVisible(engine.s.all_files)
        menu.addAction(self.fast_action)
        self.auto_action = QAction("Start with Windows", menu, checkable=True)
        self.auto_action.setChecked(winutil.autostart_enabled())
        self.auto_action.toggled.connect(winutil.set_autostart)
        menu.addAction(self.auto_action)
        menu.addAction("Open settings file", lambda: winutil.open_path(str(Settings.path())))
        menu.addSeparator()
        menu.addAction("Quit", app.quit)
        self._menu = menu
        self.setContextMenu(menu)
        self.activated.connect(self._clicked)
        self._timer = QTimer(self, interval=3000)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        self._tick()

    def _set_takeover(self, value: str) -> None:
        for v, act in self._key_actions.items():
            act.setChecked(v == value)
        self.engine.s.takeover = value
        self.engine.s.save()
        self.takeover.set_mode(value)

    def _set_fast_names(self, on: bool) -> None:
        from bws.config import data_dir

        # Windows asks for confirmation in its own dialog; the result shows up a
        # little later, so the tick is corrected once it is known.
        allfiles.request_task(on, data_dir())
        QTimer.singleShot(12000, self._sync_fast_names)
        QTimer.singleShot(45000, self._sync_fast_names)

    def _sync_fast_names(self) -> None:
        self.fast_action.setChecked(allfiles.task_installed())
        self.engine.refresh_all_files()

    def _clicked(self, reason) -> None:
        if reason in (QSystemTrayIcon.Trigger, QSystemTrayIcon.DoubleClick):
            self.popup.toggle()

    def _tick(self) -> None:
        try:
            text = self.engine.status().text
        except Exception:
            return
        self.status_action.setText(text)
        self.setToolTip(f"Better Windows Search\n{text}"[:120])


class Takeover(QObject):
    """Runs the keyboard-hook helper process and opens the popup when it says so."""

    fired = Signal()

    def __init__(self, callback):
        super().__init__()
        self.fired.connect(callback)
        self._proc: subprocess.Popen | None = None

    def set_mode(self, mode: str) -> None:
        self.stop()
        if mode not in ("win+s", "win") or not winutil.IS_WINDOWS:
            return
        cmd = winutil.python_command(windowed=False) + ["keyhook", "--mode", mode]
        try:
            self._proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                creationflags=0x08000000,  # no console window
            )
        except OSError:
            import logging

            logging.getLogger("bws.ui").exception("could not start the key helper")
            return
        threading.Thread(target=self._read, args=(self._proc,), name="bws-keyhook", daemon=True).start()

    def _read(self, proc: subprocess.Popen) -> None:
        for line in proc.stdout:
            if line.strip() == b"open":
                self.fired.emit()

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc and proc.poll() is None:
            try:
                proc.stdin.close()  # the helper exits when its input closes
                proc.wait(2)
            except (OSError, subprocess.TimeoutExpired):
                proc.kill()


def _server_name() -> str:
    return f"BetterWindowsSearch-{getpass.getuser()}"


def run(show_on_start: bool = True) -> int:
    from bws.engine import setup_logging
    from bws.service import EngineClient

    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv[:1])
    app.setApplicationName("Better Windows Search")
    app.setQuitOnLastWindowClosed(False)
    app.setWindowIcon(app_icon())
    font = QFont("Segoe UI Variable Text" if "Segoe UI Variable Text" in _families() else "Segoe UI")
    font.setPointSizeF(9.5)
    app.setFont(font)

    # Second launch just brings up the running instance.
    probe = QLocalSocket()
    probe.connectToServer(_server_name())
    if probe.waitForConnected(300):
        probe.write(b"show" if show_on_start else b"noop")
        probe.waitForBytesWritten(300)
        return 0

    # This process only draws the window and reads the index, at normal priority so
    # it answers at once; the heavy work runs in the engine process at low priority.
    setup_logging(name="bws-ui.log")
    engine = EngineClient()
    engine.start()
    popup = Popup(engine)

    server = QLocalServer(app)
    QLocalServer.removeServer(_server_name())
    server.listen(_server_name())

    def _incoming():
        conn = server.nextPendingConnection()
        if not conn:
            return
        conn.waitForReadyRead(300)
        message = bytes(conn.readAll())
        conn.disconnectFromServer()
        if message == b"quit":
            app.quit()
        elif message != b"noop":
            popup.summon()

    server.newConnection.connect(_incoming)

    hotkey = _register_hotkey(engine.s.hotkey)
    import logging

    logging.getLogger("bws.ui").info("started; hotkey: %s", hotkey or "none available")
    hk_filter = HotkeyFilter(popup.toggle)
    app.installNativeEventFilter(hk_filter)

    takeover = Takeover(popup.toggle)
    takeover.set_mode(engine.s.takeover)
    tray = Tray(engine, popup, hotkey, app)
    tray.takeover = takeover
    tray.show()

    first_run = engine.store.get_meta("welcomed") is None
    if first_run:
        engine.set_meta("welcomed", "1")
        how = f"Press {pretty_hotkey(hotkey)} any time to search." if hotkey else "Click the tray icon to search."
        tray.showMessage("Better Windows Search is running", f"{how} Your files are being indexed in the background.")
    if show_on_start:
        popup.summon()

    code = app.exec()
    winutil.unregister_hotkey(HOTKEY_ID)
    takeover.stop()
    engine.stop()
    return code


def _families() -> list[str]:
    from PySide6.QtGui import QFontDatabase

    return QFontDatabase.families()
