"""
Spokn - Custom Popover Menu & Clipboard History Window (PySide6)

Provides:
- PillPopoverMenu: Non-activating dark obsidian card anchored above the Dictation Pill
  for quick access to Clipboard, Start/Stop Dictation, Ollama toggle, Restart, and Quit.
- ClipboardWindow: 520 x 620 px non-activating dark obsidian window anchored above the
  Dictation Pill displaying the 8-hour ephemeral dictation history with one-click Copy.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import subprocess
import time
from typing import Any, Callable

from PySide6.QtCore import (
    QAbstractAnimation,
    QEasingCurve,
    QEvent,
    QParallelAnimationGroup,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QIcon,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

import config
from macos_utils import (
    configure_nonactivating_panel,
    draw_history_icon,
    format_postprocess_label,
    order_panel_front,
)
from postprocess import next_mode, normalize_mode


# -----------------------------------------------------------------------------
# Shared Helpers & Crisp Vector Icons
# -----------------------------------------------------------------------------

def _default_copy_to_clipboard(text: str) -> None:
    """Copy text to the macOS clipboard via pbcopy."""
    subprocess.run(["pbcopy"], input=text, text=True, check=True)


def _paint_card_surface(painter: QPainter, card_rect: QRectF, radius: float = 16.0) -> None:
    """Paint a soft drop shadow, dark obsidian card surface, and subtle 1 px border."""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(Qt.PenStyle.NoPen)

    steps = 8
    dy = 4.0
    for i in range(steps, 0, -1):
        progress = i / steps
        alpha = int(255 * 0.28 * (1.0 - progress) ** 2 / steps * 2.4)
        if alpha <= 0:
            continue
        spread = float(i) * 1.15
        painter.setBrush(QColor(0, 0, 0, alpha))
        shadow_rect = card_rect.adjusted(-spread, -spread + dy, spread, spread + dy)
        painter.drawRoundedRect(shadow_rect, radius + spread, radius + spread)

    painter.setBrush(QBrush(QColor("#0E0E10")))
    painter.setPen(QPen(QColor(255, 255, 255, 31), 1.0))
    painter.drawRoundedRect(card_rect.adjusted(0.5, 0.5, -0.5, -0.5), radius, radius)
    painter.restore()


def _make_icon(kind: str, color: str = "#D1D5DB", size: int = 16) -> QIcon:
    """Render crisp HiDPI vector icons for history, mic, copy, lock, and close."""
    scale = 2
    px_size = size * scale
    pixmap = QPixmap(px_size, px_size)
    pixmap.setDevicePixelRatio(scale)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(color), 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    c = size / 2.0
    if kind == "history":
        draw_history_icon(painter, QPointF(c, c), color, radius=size * 0.36, pen_width=1.5)
    elif kind == "mic":
        painter.drawRoundedRect(QRectF(c - 2.3, 2.2, 4.6, 7.2), 2.3, 2.3)
        painter.drawArc(QRectF(c - 4.5, 4.5, 9.0, 6.8), 180 * 16, 180 * 16)
        painter.drawLine(QPointF(c, 11.4), QPointF(c, 13.8))
        painter.drawLine(QPointF(c - 2.4, 13.8), QPointF(c + 2.4, 13.8))
    elif kind == "copy":
        painter.drawRoundedRect(QRectF(5.2, 5.2, 7.6, 8.6), 1.6, 1.6)
        path = QPainterPath()
        path.moveTo(5.2, 10.2)
        path.lineTo(3.8, 10.2)
        path.quadTo(3.0, 10.2, 3.0, 9.4)
        path.lineTo(3.0, 3.6)
        path.quadTo(3.0, 2.8, 3.8, 2.8)
        path.lineTo(9.4, 2.8)
        path.quadTo(10.2, 2.8, 10.2, 3.6)
        path.lineTo(10.2, 5.2)
        painter.drawPath(path)
    elif kind == "lock":
        painter.drawRoundedRect(QRectF(3.5, 7.2, 9.0, 6.6), 1.8, 1.8)
        painter.drawArc(QRectF(5.2, 2.6, 5.6, 6.6), 0, 180 * 16)
    elif kind == "close":
        r = 3.8
        painter.drawLine(QPointF(c - r, c - r), QPointF(c + r, c + r))
        painter.drawLine(QPointF(c - r, c + r), QPointF(c + r, c - r))
    elif kind == "check":
        path = QPainterPath()
        path.moveTo(3.2, 8.2)
        path.lineTo(6.4, 11.4)
        path.lineTo(12.8, 4.8)
        painter.drawPath(path)

    painter.end()
    return QIcon(pixmap)


def _make_divider() -> QFrame:
    """Create a crisp 1 px horizontal divider."""
    line = QFrame()
    line.setFixedHeight(1)
    line.setStyleSheet("background-color: rgba(255, 255, 255, 0.09); border: none;")
    return line


def _format_entry_time(timestamp: float) -> str:
    """Format timestamp as 'Just now' within 60 s or local clock time (e.g. '10:32 AM')."""
    if time.time() - timestamp < 60.0:
        return "Just now"
    return datetime.fromtimestamp(timestamp).strftime("%-I:%M %p")


def _format_duration_words(duration_sec: float, text: str) -> str:
    """Format duration and word count as '{duration}s • {words} words'."""
    dur_val = max(0.0, float(duration_sec))
    if dur_val >= 10.0 or dur_val == 0.0:
        dur_str = f"{round(dur_val)}s"
    else:
        dur_str = f"{dur_val:.1f}".rstrip("0").rstrip(".") + "s"

    word_count = len(text.split())
    word_label = "word" if word_count == 1 else "words"
    return f"{dur_str} • {word_count} {word_label}"


# -----------------------------------------------------------------------------
# Shared Non-Activating Animated Floating Card Base
# -----------------------------------------------------------------------------

class _FloatingCardBase(QWidget):
    """Base class for non-activating, Space-safe floating cards anchored above the pill."""

    dismissed = Signal()

    SHADOW_PADDING = 14
    GAP_ABOVE_PILL = 10

    def __init__(
        self,
        ignore_rects_provider: Callable[[], list[QRect]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)

        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._ignore_rects_provider = ignore_rects_provider
        self._global_click_monitor: object | None = None
        self._is_hiding = False
        self._dismiss_emitted = False

        self._show_group = QParallelAnimationGroup(self)
        self._show_opacity_anim = QPropertyAnimation(self, b"windowOpacity")
        self._show_opacity_anim.setDuration(180)
        self._show_opacity_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._show_pos_anim = QPropertyAnimation(self, b"pos")
        self._show_pos_anim.setDuration(180)
        self._show_pos_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._show_group.addAnimation(self._show_opacity_anim)
        self._show_group.addAnimation(self._show_pos_anim)

        self._hide_anim = QPropertyAnimation(self, b"windowOpacity")
        self._hide_anim.setDuration(120)
        self._hide_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._hide_anim.finished.connect(self._finish_hide)

    def is_effectively_visible(self) -> bool:
        """Return True if the card is visible and not currently fading out."""
        return self.isVisible() and not self._is_hiding

    def _stop_animations(self) -> None:
        if self._show_group.state() == QAbstractAnimation.State.Running:
            self._show_group.stop()
        if self._hide_anim.state() == QAbstractAnimation.State.Running:
            self._hide_anim.stop()

    def _emit_dismissed_once(self) -> None:
        if not self._dismiss_emitted:
            self._dismiss_emitted = True
            self.dismissed.emit()

    def _compute_anchored_origin(self, anchor_global: QPoint) -> QPoint:
        """Compute clamped top-left position so the visible card sits above anchor_global."""
        self.adjustSize()
        win_w = self.width()
        win_h = self.height()

        x = int(anchor_global.x() - win_w / 2)
        y = anchor_global.y() - (win_h - self.SHADOW_PADDING) - self.GAP_ABOVE_PILL

        screen = QApplication.screenAt(anchor_global) or QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            x = max(avail.left() + 8, min(x, avail.right() - win_w - 8))
            y = max(avail.top() + 8, min(y, avail.bottom() - win_h - 8))

        return QPoint(x, y)

    def toggle_above_point(self, anchor_global: QPoint) -> None:
        """Toggle visibility anchored cleanly above anchor_global."""
        if self.is_effectively_visible():
            self.hide_animated()
            return
        self.show_above_point(anchor_global)

    def show_above_point(self, anchor_global: QPoint) -> None:
        """Pop in smoothly (180 ms OutCubic opacity + 10 px slide) above anchor_global."""
        self._stop_animations()
        self._is_hiding = False
        self._dismiss_emitted = False

        target = self._compute_anchored_origin(anchor_global)
        start = QPoint(target.x(), target.y() + 10)

        self.setWindowOpacity(0.0)
        self.move(start)
        self.show()
        configure_nonactivating_panel(self)
        order_panel_front(self)

        self._show_opacity_anim.setStartValue(0.0)
        self._show_opacity_anim.setEndValue(1.0)
        self._show_pos_anim.setStartValue(start)
        self._show_pos_anim.setEndValue(target)
        self._show_group.start()

    def hide_immediately_for_handoff(self) -> None:
        """Hide immediately without emitting dismissed when handing off to another card."""
        if not self.isVisible():
            return
        self._stop_animations()
        self._is_hiding = False
        self._dismiss_emitted = True
        super().hide()
        self.setWindowOpacity(1.0)

    def hide_animated(self) -> None:
        """Fade out smoothly over 120 ms without stealing focus or switching Spaces."""
        if not self.isVisible() or self._is_hiding:
            return

        self._is_hiding = True
        self._stop_animations()
        self._emit_dismissed_once()

        self._hide_anim.setStartValue(self.windowOpacity())
        self._hide_anim.setEndValue(0.0)
        self._hide_anim.start()

    def _finish_hide(self) -> None:
        if not self._is_hiding:
            return
        self._is_hiding = False
        super().hide()
        self.setWindowOpacity(1.0)

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        configure_nonactivating_panel(self)
        self._install_global_click_monitor()

    def hideEvent(self, event) -> None:  # type: ignore[override]
        self._is_hiding = False
        self._remove_global_click_monitor()
        self._emit_dismissed_once()
        super().hideEvent(event)

    def changeEvent(self, event: QEvent) -> None:  # type: ignore[override]
        if event.type() == QEvent.Type.WindowDeactivate and self.is_effectively_visible():
            self.hide_animated()
        super().changeEvent(event)

    def _is_point_inside_ignored_area(self, pos: QPoint) -> bool:
        """Return True if pos falls inside this card or an ignored region such as the pill."""
        if self.geometry().contains(pos):
            return True
        if self._ignore_rects_provider is not None:
            return any(rect.contains(pos) for rect in self._ignore_rects_provider())
        return False

    def _install_global_click_monitor(self) -> None:
        """Install an AppKit global mouse monitor to dismiss the card on outside clicks."""
        if self._global_click_monitor is not None or QApplication.platformName() != "cocoa":
            return
        try:
            import AppKit

            left_mask = getattr(AppKit, "NSEventMaskLeftMouseDown", 1 << 1)
            right_mask = getattr(AppKit, "NSEventMaskRightMouseDown", 1 << 3)
            mask = left_mask | right_mask

            def _on_global_mouse(_ns_event: object) -> None:
                if self.is_effectively_visible() and not self._is_point_inside_ignored_area(
                    QCursor.pos()
                ):
                    QTimer.singleShot(0, self.hide_animated)

            ns_event_cls = getattr(AppKit, "NSEvent", None)
            if ns_event_cls is None:
                return

            self._global_click_monitor = (
                ns_event_cls.addGlobalMonitorForEventsMatchingMask_handler_(mask, _on_global_mouse)
            )
        except Exception as exc:
            print(f"[{config.APP_NAME}] Warning installing click monitor: {exc}", flush=True)

    def _remove_global_click_monitor(self) -> None:
        """Remove AppKit global mouse monitor when hidden."""
        if self._global_click_monitor is None:
            return
        try:
            import AppKit

            ns_event_cls = getattr(AppKit, "NSEvent", None)
            if ns_event_cls is not None:
                ns_event_cls.removeMonitor_(self._global_click_monitor)
        except Exception as exc:
            print(f"[{config.APP_NAME}] Warning removing click monitor: {exc}", flush=True)
        self._global_click_monitor = None

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        card_rect = QRectF(
            self.SHADOW_PADDING,
            self.SHADOW_PADDING,
            self.width() - self.SHADOW_PADDING * 2,
            self.height() - self.SHADOW_PADDING * 2,
        )
        _paint_card_surface(painter, card_rect, radius=16.0)


# -----------------------------------------------------------------------------
# Popover Action Row
# -----------------------------------------------------------------------------

class _PopoverRow(QPushButton):
    """Hover-highlighted clickable row inside PillPopoverMenu."""

    def __init__(
        self,
        text: str,
        icon: QIcon | None = None,
        hint: str = "",
        text_color: str = "#F5F5F7",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFlat(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setStyleSheet(
            """
            QPushButton {
                background-color: transparent;
                border: none;
                border-radius: 10px;
                padding: 7px 10px;
                text-align: left;
            }
            QPushButton:hover {
                background-color: rgba(255, 255, 255, 0.07);
            }
            QPushButton:pressed {
                background-color: rgba(255, 255, 255, 0.12);
            }
            """
        )

        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 1, 2, 1)
        layout.setSpacing(10)

        if icon is not None:
            icon_lbl = QLabel(self)
            icon_lbl.setPixmap(icon.pixmap(QSize(16, 16)))
            icon_lbl.setFixedSize(16, 16)
            icon_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            layout.addWidget(icon_lbl)

        self._title_label = QLabel(text, self)
        self._title_label.setStyleSheet(
            f"color: {text_color}; font-size: 13px; font-weight: 500; background: transparent;"
        )
        self._title_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout.addWidget(self._title_label, 1)

        if hint:
            hint_lbl = QLabel(hint, self)
            hint_lbl.setStyleSheet(
                "color: rgba(255, 255, 255, 0.45); font-size: 12px; font-weight: 500; background: transparent;"
            )
            hint_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            layout.addWidget(hint_lbl)

        self.setFixedHeight(34)

    def set_title(self, text: str) -> None:
        """Update row label text."""
        self._title_label.setText(text)


# -----------------------------------------------------------------------------
# PillPopoverMenu
# -----------------------------------------------------------------------------

class PillPopoverMenu(_FloatingCardBase):
    """Non-activating floating popover card anchored above the Dictation Pill."""

    open_clipboard_requested = Signal()
    toggle_dictation_requested = Signal()
    postprocess_mode_changed = Signal(str)
    restart_requested = Signal()
    quit_requested = Signal()

    SHADOW_PADDING = 14
    GAP_ABOVE_PILL = 10
    CARD_WIDTH = 272

    def __init__(
        self,
        ignore_rects_provider: Callable[[], list[QRect]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(ignore_rects_provider=ignore_rects_provider, parent=parent)
        self.setFixedWidth(self.CARD_WIDTH + self.SHADOW_PADDING * 2)

        self._postprocess_mode = normalize_mode(None)

        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(
            self.SHADOW_PADDING, self.SHADOW_PADDING, self.SHADOW_PADDING, self.SHADOW_PADDING
        )
        outer.setSpacing(0)

        card = QWidget(self)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(14, 12, 14, 10)
        card_layout.setSpacing(6)

        # 1. Header
        header_row = QHBoxLayout()
        header_row.setContentsMargins(4, 2, 4, 4)
        title_lbl = QLabel(config.APP_NAME, card)
        title_lbl.setStyleSheet("color: #FFFFFF; font-size: 14px; font-weight: 700;")
        self._status_lbl = QLabel(f"v{config.APP_VERSION} • Ready", card)
        self._status_lbl.setStyleSheet("color: #8E8E93; font-size: 12px; font-weight: 500;")
        header_row.addWidget(title_lbl)
        header_row.addStretch(1)
        header_row.addWidget(self._status_lbl)
        card_layout.addLayout(header_row)

        card_layout.addWidget(_make_divider())

        # 2. Primary Action Rows
        self._clipboard_row = _PopoverRow(
            "Open clipboard",
            icon=_make_icon("history", "#D1D5DB", 16),
            hint="↵",
            parent=card,
        )
        self._clipboard_row.clicked.connect(self._on_open_clipboard)
        card_layout.addWidget(self._clipboard_row)

        self._dictation_row = _PopoverRow(
            "Start dictation",
            icon=_make_icon("mic", "#D1D5DB", 16),
            hint="⌘⌘",
            parent=card,
        )
        self._dictation_row.clicked.connect(self._on_toggle_dictation)
        card_layout.addWidget(self._dictation_row)

        card_layout.addWidget(_make_divider())

        # 3. Info & Post-Processing Mode Selector Block
        self._mode_row = _PopoverRow(
            format_postprocess_label(self._postprocess_mode),
            icon=None,
            hint="↻",
            text_color="#D1D5DB",
            parent=card,
        )
        self._mode_row.setFixedHeight(30)
        self._mode_row.clicked.connect(self._on_mode_clicked)
        card_layout.addWidget(self._mode_row)

        ttl_hours = getattr(config, "HISTORY_TTL_HOURS", 8)
        ttl_lbl = QLabel(f"History kept for {ttl_hours} hours on this Mac", card)
        ttl_lbl.setContentsMargins(12, 0, 10, 4)
        ttl_lbl.setStyleSheet("color: #8E8E93; font-size: 12px;")
        card_layout.addWidget(ttl_lbl)

        card_layout.addWidget(_make_divider())

        # 4. Footer Rows (Restart & Quit)
        self._restart_row = _PopoverRow("Restart Spokn", text_color="#D1D5DB", parent=card)
        self._restart_row.setFixedHeight(30)
        self._restart_row.clicked.connect(self._on_restart)
        card_layout.addWidget(self._restart_row)

        self._quit_row = _PopoverRow("Quit Spokn", text_color="#F0605D", parent=card)
        self._quit_row.setFixedHeight(30)
        self._quit_row.clicked.connect(self._on_quit)
        card_layout.addWidget(self._quit_row)

        outer.addWidget(card)
        self.adjustSize()

    def update_status(self, status: str, is_recording: bool, postprocess_mode: str) -> None:
        """Synchronize live status, dictation button text, and post-processing mode."""
        self._postprocess_mode = normalize_mode(postprocess_mode)
        self._status_lbl.setText(f"v{config.APP_VERSION} • {status}")
        self._dictation_row.set_title("Stop dictation" if is_recording else "Start dictation")
        self._mode_row.set_title(format_postprocess_label(self._postprocess_mode))

    # -------------------------------------------------------------------------
    # Event & Click Handlers
    # -------------------------------------------------------------------------

    def _on_open_clipboard(self) -> None:
        self.hide_immediately_for_handoff()
        self.open_clipboard_requested.emit()

    def _on_toggle_dictation(self) -> None:
        self.toggle_dictation_requested.emit()
        self.hide_animated()

    def _on_mode_clicked(self) -> None:
        self._postprocess_mode = next_mode(self._postprocess_mode)
        self._mode_row.set_title(format_postprocess_label(self._postprocess_mode))
        self.postprocess_mode_changed.emit(self._postprocess_mode)

    def _on_restart(self) -> None:
        self.hide()
        self.restart_requested.emit()

    def _on_quit(self) -> None:
        self.hide()
        self.quit_requested.emit()


# -----------------------------------------------------------------------------
# Clipboard History Card
# -----------------------------------------------------------------------------

class _DictationCard(QFrame):
    """Single dictation history card with timestamp, metadata, wrapped text, and Copy button."""

    def __init__(
        self,
        entry: dict[str, Any],
        is_newest: bool,
        copy_callback: Callable[[str], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._full_text = str(entry.get("text", ""))
        self._copy_callback = copy_callback

        bg_color = "#18181B" if is_newest else "#121214"
        border_color = "rgba(255, 255, 255, 0.16)" if is_newest else "rgba(255, 255, 255, 0.08)"
        self.setObjectName("DictationCard")
        self.setStyleSheet(
            f"""
            QFrame#DictationCard {{
                background-color: {bg_color};
                border: 1px solid {border_color};
                border-radius: 12px;
            }}
            """
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 13, 16, 14)
        root.setSpacing(8)

        # Card header row
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        time_lbl = QLabel(_format_entry_time(float(entry.get("timestamp", time.time()))), self)
        time_lbl.setStyleSheet("color: #8E8E93; font-size: 12px; font-weight: 500; border: none;")

        dur_sec = float(entry.get("duration", 0.0))
        meta_lbl = QLabel(_format_duration_words(dur_sec, self._full_text), self)
        meta_lbl.setStyleSheet("color: #8E8E93; font-size: 12px; font-weight: 500; border: none;")

        header.addWidget(time_lbl)
        header.addStretch(1)
        header.addWidget(meta_lbl)
        root.addLayout(header)

        # Card body row (text left + Copy button right)
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(14)

        text_lbl = QLabel(self._full_text, self)
        text_lbl.setWordWrap(True)
        text_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        text_lbl.setStyleSheet(
            "color: #F5F5F7; font-size: 13.5px; line-height: 1.42; border: none;"
        )
        text_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        body.addWidget(text_lbl, 1)

        self._copy_btn = QPushButton("Copy", self)
        self._copy_btn.setIcon(_make_icon("copy", "#D1D5DB", 14))
        self._copy_btn.setIconSize(QSize(14, 14))
        self._copy_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._copy_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._copy_btn.setFixedHeight(30)
        self._copy_btn.setMinimumWidth(78)
        self._copy_btn.setStyleSheet(
            """
            QPushButton {
                background-color: #1C1C1F;
                color: #F5F5F7;
                border: 1px solid rgba(255, 255, 255, 0.12);
                border-radius: 8px;
                padding: 0 11px;
                font-size: 12.5px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #27272A;
                border-color: rgba(255, 255, 255, 0.22);
            }
            QPushButton:pressed {
                background-color: #303036;
            }
            """
        )
        self._copy_btn.clicked.connect(self._on_copy_clicked)
        body.addWidget(self._copy_btn, 0, Qt.AlignmentFlag.AlignVCenter)

        root.addLayout(body)

        self._reset_timer = QTimer(self)
        self._reset_timer.setSingleShot(True)
        self._reset_timer.setInterval(1500)
        self._reset_timer.timeout.connect(self._reset_copy_button)

    def _on_copy_clicked(self) -> None:
        try:
            self._copy_callback(self._full_text)
        except Exception as exc:
            print(f"[{config.APP_NAME}] Copy failed: {exc}", flush=True)
            return

        self._copy_btn.setIcon(_make_icon("check", "#FFFFFF", 14))
        self._copy_btn.setText("Copied")
        self._reset_timer.start()

    def _reset_copy_button(self) -> None:
        self._copy_btn.setIcon(_make_icon("copy", "#D1D5DB", 14))
        self._copy_btn.setText("Copy")


# -----------------------------------------------------------------------------
# ClipboardWindow
# -----------------------------------------------------------------------------

class ClipboardWindow(_FloatingCardBase):
    """Non-activating 520 x 620 px Clipboard History window anchored above the pill."""

    toggle_dictation_requested = Signal()
    postprocess_mode_changed = Signal(str)

    SHADOW_PADDING = 16
    GAP_ABOVE_PILL = 12
    WINDOW_WIDTH = 520
    WINDOW_HEIGHT = 620

    def __init__(
        self,
        copy_callback: Callable[[str], None] | None = None,
        ignore_rects_provider: Callable[[], list[QRect]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(ignore_rects_provider=ignore_rects_provider, parent=parent)
        self._copy_callback = copy_callback or _default_copy_to_clipboard
        self._postprocess_mode = normalize_mode(None)
        self._drag_offset: QPoint | None = None

        self.setFixedSize(
            self.WINDOW_WIDTH + self.SHADOW_PADDING * 2,
            self.WINDOW_HEIGHT + self.SHADOW_PADDING * 2,
        )

        self._build_ui()
        self.set_entries([])

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(
            self.SHADOW_PADDING, self.SHADOW_PADDING, self.SHADOW_PADDING, self.SHADOW_PADDING
        )
        outer.setSpacing(0)

        card = QWidget(self)
        root = QVBoxLayout(card)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # 1. Top Bar (draggable handle)
        self._top_bar = QWidget(card)
        top_layout = QHBoxLayout(self._top_bar)
        top_layout.setContentsMargins(22, 16, 22, 14)
        top_layout.setSpacing(12)

        icon_lbl = QLabel(self._top_bar)
        icon_lbl.setFixedSize(28, 28)
        icon_path = config.get_resource_path("assets", "app-icon.png")
        if icon_path.exists():
            pm = QPixmap(str(icon_path)).scaled(
                28,
                28,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            icon_lbl.setPixmap(pm)
        else:
            icon_lbl.setText("S")
            icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            icon_lbl.setStyleSheet(
                "background-color: #18181B; border: 1px solid rgba(255, 255, 255, 0.12); "
                "color: #FFFFFF; border-radius: 7px; font-size: 14px; font-weight: 700;"
            )
        top_layout.addWidget(icon_lbl)

        brand_col = QVBoxLayout()
        brand_col.setContentsMargins(0, 0, 0, 0)
        brand_col.setSpacing(1)
        brand_title = QLabel(config.APP_NAME, self._top_bar)
        brand_title.setStyleSheet("color: #FFFFFF; font-size: 14px; font-weight: 700;")
        brand_sub = QLabel(f"v{config.APP_VERSION} · Offline", self._top_bar)
        brand_sub.setStyleSheet("color: #8E8E93; font-size: 11.5px;")
        brand_col.addWidget(brand_title)
        brand_col.addWidget(brand_sub)
        top_layout.addLayout(brand_col)
        top_layout.addStretch(1)

        # Status Pill
        status_pill = QFrame(self._top_bar)
        status_pill.setStyleSheet(
            """
            QFrame {
                background-color: #18181B;
                border: 1px solid rgba(255, 255, 255, 0.10);
                border-radius: 13px;
            }
            """
        )
        pill_layout = QHBoxLayout(status_pill)
        pill_layout.setContentsMargins(10, 4, 11, 4)
        pill_layout.setSpacing(6)

        self._status_dot = QFrame(status_pill)
        self._status_dot.setFixedSize(6, 6)
        self._status_dot.setStyleSheet(
            "background-color: #F0605D; border-radius: 3px; border: none;"
        )
        self._status_text = QLabel("Ready", status_pill)
        self._status_text.setStyleSheet(
            "color: #E5E7EB; font-size: 12px; font-weight: 500; border: none;"
        )
        pill_layout.addWidget(self._status_dot)
        pill_layout.addWidget(self._status_text)
        top_layout.addWidget(status_pill)

        # Circular Close Button
        close_btn = QPushButton(self._top_bar)
        close_btn.setFixedSize(28, 28)
        close_btn.setIcon(_make_icon("close", "#D1D5DB", 14))
        close_btn.setIconSize(QSize(14, 14))
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        close_btn.setStyleSheet(
            """
            QPushButton {
                background-color: #1C1C1F;
                border: none;
                border-radius: 14px;
            }
            QPushButton:hover {
                background-color: #27272A;
            }
            """
        )
        close_btn.clicked.connect(self.hide_animated)
        top_layout.addWidget(close_btn)

        root.addWidget(self._top_bar)
        root.addWidget(_make_divider())

        # 2. Heading & Subheader
        body_wrap = QVBoxLayout()
        body_wrap.setContentsMargins(24, 18, 24, 14)
        body_wrap.setSpacing(12)

        heading_col = QVBoxLayout()
        heading_col.setSpacing(3)
        heading_lbl = QLabel("Clipboard", card)
        heading_lbl.setStyleSheet("color: #FFFFFF; font-size: 22px; font-weight: 700;")
        sub_lbl = QLabel("Recent dictations stored locally on this Mac.", card)
        sub_lbl.setStyleSheet("color: #8E8E93; font-size: 13px;")
        heading_col.addWidget(heading_lbl)
        heading_col.addWidget(sub_lbl)
        body_wrap.addLayout(heading_col)

        subhead_row = QHBoxLayout()
        subhead_row.setContentsMargins(0, 4, 0, 0)
        today_lbl = QLabel("TODAY", card)
        today_lbl.setStyleSheet(
            "color: #8E8E93; font-size: 11px; font-weight: 600; letter-spacing: 0.8px;"
        )
        self._count_lbl = QLabel("0 dictations", card)
        self._count_lbl.setStyleSheet("color: #8E8E93; font-size: 12.5px; font-weight: 500;")
        subhead_row.addWidget(today_lbl)
        subhead_row.addStretch(1)
        subhead_row.addWidget(self._count_lbl)
        body_wrap.addLayout(subhead_row)

        # 3. Scrollable Dictation Cards Area
        self._scroll_area = QScrollArea(card)
        self._scroll_area.setWidgetResizable(True)
        self._scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll_area.setStyleSheet(
            """
            QScrollArea { background: transparent; border: none; }
            QScrollBar:vertical {
                background: transparent;
                width: 6px;
                margin: 2px 0;
            }
            QScrollBar::handle:vertical {
                background: rgba(255, 255, 255, 0.18);
                border-radius: 3px;
                min-height: 28px;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            """
        )

        self._cards_container = QWidget()
        self._cards_container.setStyleSheet("background: transparent;")
        self._cards_layout = QVBoxLayout(self._cards_container)
        self._cards_layout.setContentsMargins(0, 0, 4, 0)
        self._cards_layout.setSpacing(10)
        self._scroll_area.setWidget(self._cards_container)
        body_wrap.addWidget(self._scroll_area, 1)

        root.addLayout(body_wrap, 1)
        root.addWidget(_make_divider())

        # 4. Footer
        footer = QHBoxLayout()
        footer.setContentsMargins(24, 14, 24, 16)
        footer.setSpacing(12)

        footer_left = QVBoxLayout()
        footer_left.setSpacing(6)

        privacy_row = QHBoxLayout()
        privacy_row.setSpacing(6)
        lock_lbl = QLabel(card)
        lock_lbl.setPixmap(_make_icon("lock", "#8E8E93", 13).pixmap(QSize(13, 13)))
        ttl_hours = getattr(config, "HISTORY_TTL_HOURS", 8)
        privacy_txt = QLabel(f"On this Mac only • Cleared after {ttl_hours} hours", card)
        privacy_txt.setStyleSheet("color: #8E8E93; font-size: 12px;")
        privacy_row.addWidget(lock_lbl)
        privacy_row.addWidget(privacy_txt)
        privacy_row.addStretch(1)

        hint_lbl = QLabel("Double-tap Right ⌘ to dictate", card)
        hint_lbl.setStyleSheet("color: #8E8E93; font-size: 12px;")

        footer_left.addLayout(privacy_row)
        footer_left.addWidget(hint_lbl)
        footer.addLayout(footer_left, 1)

        footer_right = QVBoxLayout()
        footer_right.setSpacing(5)
        footer_right.setAlignment(Qt.AlignmentFlag.AlignRight)

        self._dictate_btn = QPushButton("  Start dictation", card)
        self._dictate_btn.setIcon(_make_icon("mic", "#FFFFFF", 15))
        self._dictate_btn.setIconSize(QSize(15, 15))
        self._dictate_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._dictate_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._dictate_btn.setFixedHeight(36)
        self._dictate_btn.setMinimumWidth(156)
        self._dictate_btn.setStyleSheet(
            """
            QPushButton {
                background-color: #F0605D;
                color: #FFFFFF;
                border: none;
                border-radius: 18px;
                padding: 0 18px;
                font-size: 13px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #E0524F;
            }
            QPushButton:pressed {
                background-color: #CC4542;
            }
            """
        )
        self._dictate_btn.clicked.connect(self.toggle_dictation_requested.emit)

        self._mode_btn = QPushButton(format_postprocess_label(self._postprocess_mode), card)
        self._mode_btn.setFlat(True)
        self._mode_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._mode_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._mode_btn.setStyleSheet(
            """
            QPushButton {
                background: transparent;
                border: none;
                color: #8E8E93;
                font-size: 11.5px;
                padding: 0;
                text-align: right;
            }
            QPushButton:hover {
                color: #FFFFFF;
            }
            """
        )
        self._mode_btn.clicked.connect(self._on_footer_mode_clicked)

        footer_right.addWidget(self._dictate_btn, 0, Qt.AlignmentFlag.AlignRight)
        footer_right.addWidget(self._mode_btn, 0, Qt.AlignmentFlag.AlignRight)
        footer.addLayout(footer_right)

        root.addLayout(footer)
        outer.addWidget(card)

    def _on_footer_mode_clicked(self) -> None:
        self._postprocess_mode = next_mode(self._postprocess_mode)
        self._mode_btn.setText(format_postprocess_label(self._postprocess_mode))
        self.postprocess_mode_changed.emit(self._postprocess_mode)

    def update_status(self, status: str, is_recording: bool, postprocess_mode: str) -> None:
        """Update top-bar status badge, dictation button, and post-processing mode indicator."""
        self._postprocess_mode = normalize_mode(postprocess_mode)
        self._status_text.setText(status)
        self._dictate_btn.setText("  Stop dictation" if is_recording else "  Start dictation")
        self._mode_btn.setText(format_postprocess_label(self._postprocess_mode))

    def set_entries(self, entries: list[dict[str, Any]]) -> None:
        """Populate scrollable dictation cards from history entries."""
        while self._cards_layout.count():
            item = self._cards_layout.takeAt(0)
            if item is not None:
                widget = item.widget()
                if widget is not None:
                    widget.deleteLater()

        count = len(entries)
        noun = "dictation" if count == 1 else "dictations"
        self._count_lbl.setText(f"{count} {noun}")

        if not entries:
            ttl_hours = getattr(config, "HISTORY_TTL_HOURS", 8)
            empty_lbl = QLabel(f"No dictations in the last {ttl_hours} hours.", self._cards_container)
            empty_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty_lbl.setStyleSheet("color: #8E8E93; font-size: 13.5px; padding: 48px 12px;")
            self._cards_layout.addWidget(empty_lbl)
            self._cards_layout.addStretch(1)
            return

        for idx, entry in enumerate(entries):
            card = _DictationCard(
                entry=entry,
                is_newest=(idx == 0),
                copy_callback=self._copy_callback,
                parent=self._cards_container,
            )
            self._cards_layout.addWidget(card)

        self._cards_layout.addStretch(1)

    # -------------------------------------------------------------------------
    # Draggable Top Bar & Escape Key Handling
    # -------------------------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            top_rect = self._top_bar.geometry().translated(
                self.SHADOW_PADDING, self.SHADOW_PADDING
            )
            if top_rect.contains(event.position().toPoint()):
                self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        self._drag_offset = None
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:  # type: ignore[override]
        if event.key() == Qt.Key.Key_Escape:
            self.hide_animated()
            return
        super().keyPressEvent(event)


# -----------------------------------------------------------------------------
# LiveTranscriptCard (Minimal Live Dictation Preview Above the Pill)
# -----------------------------------------------------------------------------

class LiveTranscriptCard(_FloatingCardBase):
    """Minimal non-activating live transcript card anchored above the Dictation Pill.

    Displays a pulsing status indicator ("Listening..." / "Formatting...") and live
    cleaned transcript text while dictating. Contains no Copy or Close buttons and
    never dismisses on outside clicks so the user can interact with target apps freely.
    """

    SHADOW_PADDING = 14
    GAP_ABOVE_PILL = 10
    CARD_WIDTH = 420
    MIN_TEXT_HEIGHT = 44
    MAX_TEXT_HEIGHT = 136

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(ignore_rects_provider=None, parent=parent)
        self.setFixedWidth(self.CARD_WIDTH + self.SHADOW_PADDING * 2)
        self._has_text = False
        self._pulse_high = True

        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(520)
        self._pulse_timer.timeout.connect(self._toggle_pulse)

        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(
            self.SHADOW_PADDING, self.SHADOW_PADDING, self.SHADOW_PADDING, self.SHADOW_PADDING
        )
        outer.setSpacing(0)

        card = QWidget(self)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 11, 14, 13)
        layout.setSpacing(8)

        # Minimal header: pulsing dot + status text only (no Copy or Close buttons)
        header = QHBoxLayout()
        header.setContentsMargins(2, 0, 2, 0)
        header.setSpacing(8)

        self._dot = QFrame(card)
        self._dot.setFixedSize(7, 7)
        self._dot.setStyleSheet("background-color: #F0605D; border-radius: 3.5px; border: none;")

        self._status_lbl = QLabel("Listening...", card)
        self._status_lbl.setStyleSheet(
            "color: #A1A1AA; font-size: 12.5px; font-weight: 500; background: transparent;"
        )

        header.addWidget(self._dot)
        header.addWidget(self._status_lbl)
        header.addStretch(1)
        layout.addLayout(header)

        # Inner dark rounded box holding auto-scrolling live transcript
        text_box = QFrame(card)
        text_box.setObjectName("LiveTextBox")
        text_box.setStyleSheet(
            """
            QFrame#LiveTextBox {
                background-color: #18181B;
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 10px;
            }
            """
        )
        box_layout = QVBoxLayout(text_box)
        box_layout.setContentsMargins(12, 9, 10, 9)
        box_layout.setSpacing(0)

        self._scroll = QScrollArea(text_box)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setFixedHeight(self.MIN_TEXT_HEIGHT)
        self._scroll.setStyleSheet(
            """
            QScrollArea { background: transparent; border: none; }
            QScrollBar:vertical {
                background: transparent;
                width: 4px;
                margin: 2px 0;
            }
            QScrollBar::handle:vertical {
                background: rgba(255, 255, 255, 0.18);
                border-radius: 2px;
                min-height: 20px;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            """
        )

        self._text_lbl = QLabel("Speak now...", self._scroll)
        self._text_lbl.setWordWrap(True)
        self._text_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self._text_lbl.setStyleSheet(
            "color: #71717A; font-size: 13.5px; line-height: 1.42; background: transparent; border: none;"
        )
        self._scroll.setWidget(self._text_lbl)
        box_layout.addWidget(self._scroll)

        layout.addWidget(text_box)
        outer.addWidget(card)
        self.adjustSize()

    def _toggle_pulse(self) -> None:
        self._pulse_high = not self._pulse_high
        color = "#F0605D" if self._pulse_high else "rgba(240, 96, 93, 0.42)"
        self._dot.setStyleSheet(f"background-color: {color}; border-radius: 3.5px; border: none;")

    def _install_global_click_monitor(self) -> None:
        """No-op: live preview must stay open while user clicks in target apps."""
        return

    def changeEvent(self, event: QEvent) -> None:  # type: ignore[override]
        """Do not auto-hide on WindowDeactivate while actively dictating."""
        QWidget.changeEvent(self, event)

    def _resize_to_scroll_height(
        self, target_h: int, anchor_global: QPoint | None = None
    ) -> None:
        """Resize the scroll viewport and synchronously recalculate ancestor layouts."""
        clamped_h = max(self.MIN_TEXT_HEIGHT, min(self.MAX_TEXT_HEIGHT, target_h))
        self._scroll.setFixedHeight(clamped_h)
        # Invalidate and activate layouts bottom-up so cached sizeHints update synchronously
        # without waiting for a deferred Qt LayoutRequest event.
        widget: QWidget | None = self._scroll.parentWidget()
        while widget is not None:
            lay = widget.layout()
            if lay is not None:
                lay.invalidate()
                lay.activate()
            widget.updateGeometry()
            if widget is self:
                break
            widget = widget.parentWidget()

        hint_h = self.sizeHint().height()
        if hint_h > 0:
            self.resize(self.width(), hint_h)
        if anchor_global is not None and self.is_effectively_visible():
            self.move(self._compute_anchored_origin(anchor_global))

    def start_session(self, anchor_global: QPoint) -> None:
        """Reset text, set status to Listening..., and pop up above the pill."""
        self._has_text = False
        self._status_lbl.setText("Listening...")
        self._text_lbl.setText("Speak now...")
        self._text_lbl.setStyleSheet(
            "color: #71717A; font-size: 13.5px; line-height: 1.42; background: transparent; border: none;"
        )
        self._resize_to_scroll_height(self.MIN_TEXT_HEIGHT)
        self._pulse_high = True
        self._dot.setStyleSheet("background-color: #F0605D; border-radius: 3.5px; border: none;")
        self._pulse_timer.start()
        self.show_above_point(anchor_global)

    def set_status(self, status_text: str) -> None:
        """Update header status label (e.g. 'Listening...' or 'Formatting...')."""
        self._status_lbl.setText(status_text)

    def set_transcript(self, text: str, anchor_global: QPoint | None = None) -> None:
        """Update live transcript text, grow height smoothly up to max, and scroll to bottom."""
        cleaned = (text or "").strip()
        if not cleaned:
            return

        if not self._has_text:
            self._has_text = True
            self._text_lbl.setStyleSheet(
                "color: #F5F5F7; font-size: 13.5px; line-height: 1.42; background: transparent; border: none;"
            )

        self._text_lbl.setText(cleaned)
        vp_w = self._scroll.viewport().width()
        viewport_w = vp_w if (self.isVisible() and vp_w > 120) else (self.CARD_WIDTH - 54)
        if self._text_lbl.hasHeightForWidth():
            content_h = self._text_lbl.heightForWidth(viewport_w) + 10
        else:
            self._text_lbl.adjustSize()
            content_h = self._text_lbl.sizeHint().height() + 10

        self._resize_to_scroll_height(content_h, anchor_global=anchor_global)

        sb = self._scroll.verticalScrollBar()
        sb.setValue(sb.maximum())

    def hide_animated(self) -> None:
        self._pulse_timer.stop()
        super().hide_animated()

    def hideEvent(self, event) -> None:  # type: ignore[override]
        self._pulse_timer.stop()
        super().hideEvent(event)
