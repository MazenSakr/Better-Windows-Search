"""The search popup, tray icon and global hotkey."""

from __future__ import annotations

import ctypes
import getpass
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes

from PySide6.QtCore import (
    QAbstractListModel,
    QAbstractNativeEventFilter,
    QEvent,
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
from PySide6.QtNetwork import QLocalServer, QLocalSocket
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

from bws import winutil
from bws.config import Settings
from bws.kinds import AUDIO, CODE, DOC, FOLDER, IMAGE, TEXT, VIDEO
from bws.search import Result, describe, pretty_dir

HOTKEY_ID = 0xB05
FALLBACK_HOTKEYS = ["ctrl+alt+space", "win+alt+space", "ctrl+shift+space"]
WIDTH = 900
LIST_WIDTH = 560
MAX_LIST_HEIGHT = 440
THUMB = 320

FILTERS: list[tuple[str, set[str] | None]] = [
    ("All", None),
    ("Documents", {DOC, TEXT}),
    ("Images", {IMAGE}),
    ("Audio", {AUDIO}),
    ("Video", {VIDEO}),
    ("Code", {CODE}),
    ("Folders", {FOLDER}),
]

WHY_LABEL = {"name": "Name", "text": "Inside", "meaning": "Meaning"}

DARK = dict(
    bg="#1f2126", border="#3a3d45", text="#f2f3f5", dim="#9aa0ab", faint="#6b717c",
    sel="#2f3440", accent="#7aa2ff", chip="#2a2d34", chip_on="#3b4a6b", field="#f2f3f5",
)
LIGHT = dict(
    bg="#fbfbfc", border="#d5d8de", text="#16181d", dim="#5d6470", faint="#8b919c",
    sel="#e8edf7", accent="#2f5fd0", chip="#eef0f3", chip_on="#d3def7", field="#16181d",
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

    def get(self, r: Result) -> QIcon:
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


class Popup(QWidget):
    names_ready = Signal(int, list)
    full_ready = Signal(int, list)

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
        self._shown_at = 0.0
        self.thumbs = Thumbs()
        self.icons = Icons()

        self._build()
        self.names_ready.connect(self._on_names)
        self.full_ready.connect(self._on_full)
        self._debounce = QTimer(self, singleShot=True, interval=140)
        self._debounce.timeout.connect(self._run_full)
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

        self.input = QLineEdit(objectName="input", placeholderText="Search your files by name, contents or meaning")
        self.input.setClearButtonEnabled(True)
        self.input.textChanged.connect(self._on_text)
        self.input.installEventFilter(self)
        col.addWidget(self.input)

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
        col.addWidget(self.empty)

        foot = QHBoxLayout()
        foot.setContentsMargins(18, 8, 18, 10)
        self.status = QLabel(objectName="foot")
        self.hints = QLabel("↵ open    Ctrl+↵ show in folder    Ctrl+C copy path    Tab filter", objectName="foot")
        foot.addWidget(self.status, 1)
        foot.addWidget(self.hints)
        self.footer = QFrame(objectName="footer")
        self.footer.setLayout(foot)
        col.addWidget(self.footer)

        self.setStyleSheet(
            f"""
            #card {{ background: {c['bg']}; border: 1px solid {c['border']}; border-radius: 14px; }}
            #input {{ background: transparent; border: none; color: {c['field']}; font-size: 20px;
                      padding: 18px 20px 12px 20px; selection-background-color: {c['accent']}; }}
            #chip {{ background: {c['chip']}; color: {c['dim']}; border: none; border-radius: 11px;
                     padding: 4px 12px; font-size: 12px; }}
            #chip:checked {{ background: {c['chip_on']}; color: {c['text']}; }}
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

    def hideEvent(self, e):
        self._status_timer.stop()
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
        if gen != self._gen or not text:
            return
        try:
            # Until the model has loaded, answer from names and document text alone.
            results = self.engine.search(text, kinds, semantic=self.engine.semantic_ready)
            self.full_ready.emit(gen, results)
        except Exception:
            import logging

            logging.getLogger("bws.ui").exception("search failed")

    def _on_names(self, gen: int, results: list) -> None:
        if gen == self._gen and (results or not self.model.items):
            self._show(results, final=False)

    def _on_full(self, gen: int, results: list) -> None:
        if gen == self._gen:
            self._show(results)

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
                self.empty.setText(f"Nothing found.{more}")
                self.empty.show()
            elif not typed:
                self.empty.setText(
                    "Try a filename, a phrase from a document, or a description like\n"
                    "“photo of a dog on the beach” or “invoice from the plumber”."
                )
                self.empty.show()
        self.adjustSize()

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
        if r.kind != FOLDER:
            meta.append(f"{human_size(r.size)} · modified {human_when(r.mtime)}")
        where = describe(r)
        if where:
            meta.append(f"Best match {where}")
        self.pv_meta.setText("\n".join(meta))
        self.pv_snippet.setText(r.snippet)

    def _refresh_status(self) -> None:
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

    # -- actions --------------------------------------------------------------

    def _open(self, reveal: bool = False) -> None:
        r = self._current()
        if not r:
            return
        self.hide()
        try:
            if reveal:
                winutil.reveal_in_explorer(r.path)
            else:
                winutil.open_path(r.path)
        except OSError:
            winutil.reveal_in_explorer(r.path)

    def _move(self, delta: int) -> None:
        n = len(self.model.items)
        if n:
            row = (self.list.currentIndex().row() + delta) % n
            self.list.setCurrentIndex(self.model.index(row))
            self.list.scrollTo(self.model.index(row))

    def eventFilter(self, obj, event):
        if obj is self.input and event.type() == QEvent.KeyPress:
            key, mods = event.key(), event.modifiers()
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
                self._open(reveal=bool(mods & Qt.ControlModifier))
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


def _server_name() -> str:
    return f"BetterWindowsSearch-{getpass.getuser()}"


def run(show_on_start: bool = True) -> int:
    from bws.engine import Engine, setup_logging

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

    setup_logging()
    winutil.lower_process_priority()
    engine = Engine()
    popup = Popup(engine)

    server = QLocalServer(app)
    QLocalServer.removeServer(_server_name())
    server.listen(_server_name())

    def _incoming():
        conn = server.nextPendingConnection()
        if not conn:
            return
        conn.waitForReadyRead(300)
        wants_popup = bytes(conn.readAll()) != b"noop"
        conn.disconnectFromServer()
        if wants_popup:
            popup.summon()

    server.newConnection.connect(_incoming)

    hotkey = _register_hotkey(engine.s.hotkey)
    import logging

    logging.getLogger("bws.ui").info("started; hotkey: %s", hotkey or "none available")
    hk_filter = HotkeyFilter(popup.toggle)
    app.installNativeEventFilter(hk_filter)

    tray = Tray(engine, popup, hotkey, app)
    tray.show()
    engine.start()

    first_run = engine.store.get_meta("welcomed") is None
    if first_run:
        engine.store.set_meta("welcomed", "1")
        how = f"Press {pretty_hotkey(hotkey)} any time to search." if hotkey else "Click the tray icon to search."
        tray.showMessage("Better Windows Search is running", f"{how} Your files are being indexed in the background.")
    if show_on_start:
        popup.summon()

    code = app.exec()
    winutil.unregister_hotkey(HOTKEY_ID)
    engine.stop()
    return code


def _families() -> list[str]:
    from PySide6.QtGui import QFontDatabase

    return QFontDatabase.families()
