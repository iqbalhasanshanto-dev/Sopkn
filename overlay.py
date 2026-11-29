"""
Spokn - Dictation Pill Overlay (PySide6)

Non-activating, always-on-top, translucent macOS desktop capsule overlay:
- Anchored bottom-center of the primary display with a fixed 12 px bottom inset.
- Classic Figma recording states:
  - IDLE: 36 x 6 px resting bar (or expanded quick-menu capsule if PILL_ALWAYS_EXPANDED)
  - LISTENING / SPEAKING: 134 x 40 px capsule with Cancel (×), bold 10-bar 60 FPS
    waveform (up to 22 px), and coral-red Stop (■) button
  - COLLAPSING / PROCESSING: smooth collapse into flat 10-bar wave + 3 pulsing dots
  - MENU: 168 x 38 px quick-menu capsule (S | 7-bar wave + coral dot | ↺ | •••)
    shown on right-click or while Popover / Clipboard is open
- Uses NSWindowStyleMaskNonactivatingPanel so clicks never steal cursor focus.
"""

from __future__ import annotations

from enum import Enum
import math
from pathlib import Path
import signal
import sys

from PySide6.QtCore import (
    QEasingCurve,
    QEvent,
    QPoint,
    QPointF,
    QRectF,
    QSizeF,
    Qt,
    QTimer,
    QVariantAnimation,
    Signal,
)
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import QApplication, QWidget

import config


class PillState(str, Enum):
    """Visual states of the Spokn Dictation Pill."""

    IDLE = "idle"
    LISTENING = "listening"
    SPEAKING = "speaking"
    COLLAPSING = "collapsing"
    PROCESSING = "processing"
    MENU = "menu"


def _load_white_logo_mark(logo_path: Path) -> QImage | None:
    """Extract the crisp white S mark from logo.png with luminance-to-alpha transparency."""
    if not logo_path.exists():
        return None

    img = QImage(str(logo_path))
    if img.isNull():
        return None

    width, height = img.width(), img.height()
    min_x, max_x = width, -1
    min_y, max_y = height, -1

    for y in range(height):
        for x in range(width):
            c = img.pixelColor(x, y)
            lum = 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()
            if lum > 128:
                min_x = min(min_x, x)
                max_x = max(max_x, x)
                min_y = min(min_y, y)
                max_y = max(max_y, y)

    if min_x > max_x or min_y > max_y:
        return None

    crop_w = max_x - min_x + 1
    crop_h = max_y - min_y + 1
    s_img = QImage(crop_w, crop_h, QImage.Format.Format_ARGB32)
    s_img.fill(Qt.GlobalColor.transparent)

    for y in range(crop_h):
        for x in range(crop_w):
            c = img.pixelColor(min_x + x, min_y + y)
            lum = 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()
            if lum > 40:
                alpha = int(min(255.0, lum))
                s_img.setPixelColor(x, y, QColor(255, 255, 255, alpha))

    return s_img


class DictationPillOverlay(QWidget):
    """Floating, non-activating macOS desktop overlay rendering the Spokn Dictation Pill."""

    # Interactive signals
    idle_clicked = Signal()
    cancel_clicked = Signal()
    stop_clicked = Signal()
    history_clicked = Signal()
    menu_requested = Signal(object)  # Global QPoint
    menu_dismissed = Signal()

    # Geometry constants
    PADDING = 28.0
    BOTTOM_INSET = 12.0
    MENU_SIZE = (168.0, 38.0)

    # MENU capsule layout offsets (relative to pill_rect.left())
    DIVIDER_OFFSET_X = 95.0
    HISTORY_CENTER_X = 114.0
    MENU_SPLIT_X = 131.0
    MORE_CENTER_X = 146.0

    # State dimensions (width, height)
    STATE_SIZES = {
        PillState.IDLE: (36.0, 6.0),
        PillState.LISTENING: (134.0, 40.0),
        PillState.SPEAKING: (134.0, 40.0),
        PillState.COLLAPSING: (104.0, 30.0),
        PillState.PROCESSING: (92.0, 28.0),
        PillState.MENU: MENU_SIZE,
    }

    # Colors
    COLOR_PILL_BG = QColor("#0A0A0A")
    COLOR_WHITE = QColor("#FFFFFF")
    COLOR_STOP_RED = QColor("#F0605D")
    COLOR_CANCEL_BG = QColor(255, 255, 255, 46)
    COLOR_DIVIDER = QColor(255, 255, 255, 41)       # rgba(255, 255, 255, 0.16)
    COLOR_ICON_MUTED = QColor(255, 255, 255, 215)
    COLOR_HOVER_BG = QColor(255, 255, 255, 24)
    COLOR_DOT_INACTIVE = QColor(255, 255, 255, 76)

    # 10-bar recording waveform (2 px wide, 3 px gap = 47 px span, max height 22 px)
    NUM_RECORDING_BARS = 10
    RECORDING_WAVE_FLAT = [2.0] * NUM_RECORDING_BARS
    MENU_WAVE_FLAT = [2.0] * 7

    def __init__(self, parent: QWidget | None = None) -> None:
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
        self.setMouseTracking(True)

        self._logo_image = _load_white_logo_mark(Path(__file__).parent / "logo.png")
        self._hover_zone: str | None = None

        self._state = PillState.IDLE
        idle_w, idle_h = self._target_size_for_state(PillState.IDLE)
        self._current_w = idle_w
        self._current_h = idle_h

        # Live vocal level (0.0 to 1.0) and animated 10-bar heights
        self._audio_level: float = 0.0
        self._smoothed_level: float = 0.0
        self._wave_phase: float = 0.0
        self._audio_bands: list[float] = [0.0] * self.NUM_RECORDING_BARS
        self._bar_heights: list[float] = list(self.RECORDING_WAVE_FLAT)

        # Spring morph animation (220 ms OutBack)
        self._morph_anim = QVariantAnimation(self)
        self._morph_anim.setDuration(220)
        spring_curve = QEasingCurve(QEasingCurve.Type.OutBack)
        spring_curve.setOvershoot(1.15)
        self._morph_anim.setEasingCurve(spring_curve)
        self._morph_anim.valueChanged.connect(self._on_morph_frame)

        # 60 FPS (16 ms) waveform animation timer
        self._waveform_timer = QTimer(self)
        self._waveform_timer.setInterval(16)
        self._waveform_timer.timeout.connect(self._on_waveform_tick)

        # 160 ms pulsing sequencer for Processing dots
        self._processing_phase = 0
        self._processing_timer = QTimer(self)
        self._processing_timer.setInterval(160)
        self._processing_timer.timeout.connect(self._on_processing_tick)

        # 220 ms auto-collapse timer (Collapsing -> Processing)
        self._collapse_timer = QTimer(self)
        self._collapse_timer.setSingleShot(True)
        self._collapse_timer.setInterval(220)
        self._collapse_timer.timeout.connect(lambda: self.set_state(PillState.PROCESSING))

        self._update_geometry()

    # -------------------------------------------------------------------------
    # Public State & Geometry API
    # -------------------------------------------------------------------------

    @property
    def state(self) -> PillState:
        """Return the current visual state of the pill."""
        return self._state

    def _is_always_expanded(self) -> bool:
        """Return True if config keeps the pill in MENU layout during IDLE."""
        return bool(getattr(config, "PILL_ALWAYS_EXPANDED", False))

    def _is_menu_layout(self) -> bool:
        """Return True when the pill should render the quick-menu capsule layout."""
        return self._state == PillState.MENU or (
            self._state == PillState.IDLE and self._is_always_expanded()
        )

    def _target_size_for_state(self, state: PillState) -> tuple[float, float]:
        """Resolve target capsule dimensions for the given PillState."""
        if state == PillState.IDLE and self._is_always_expanded():
            return self.MENU_SIZE
        return self.STATE_SIZES[state]

    def pill_top_center_global(self) -> QPoint:
        """Return the global screen coordinate at the top-center edge of the target pill."""
        screen = QApplication.primaryScreen()
        if screen is None:
            return self.mapToGlobal(
                QPoint(round(self.PADDING + self._current_w / 2.0), round(self.PADDING))
            )

        geo = screen.geometry()
        _, target_h = self._target_size_for_state(self._state)
        center_x = round(geo.x() + geo.width() / 2.0)
        top_y = round(geo.y() + geo.height() - self.BOTTOM_INSET - target_h)
        return QPoint(center_x, top_y)

    def set_state(self, state: PillState) -> None:
        """Transition the pill to a new visual state with a 220 ms spring animation."""
        if self._state == state:
            return

        self._state = state
        self._hover_zone = None
        target_w, target_h = self._target_size_for_state(state)

        if state in (PillState.LISTENING, PillState.SPEAKING):
            if not self._waveform_timer.isActive():
                self._waveform_timer.start()
        else:
            self._waveform_timer.stop()
            self._audio_level = 0.0
            self._smoothed_level = 0.0
            self._wave_phase = 0.0
            self._audio_bands = [0.0] * self.NUM_RECORDING_BARS
            self._bar_heights = list(self.RECORDING_WAVE_FLAT)

        if state == PillState.PROCESSING:
            if not self._processing_timer.isActive():
                self._processing_timer.start()
        else:
            self._processing_timer.stop()

        if state == PillState.COLLAPSING:
            self._collapse_timer.start()
        else:
            self._collapse_timer.stop()

        self._morph_anim.stop()
        self._morph_anim.setStartValue(QSizeF(self._current_w, self._current_h))
        self._morph_anim.setEndValue(QSizeF(target_w, target_h))
        self._morph_anim.start()

    def set_audio_bands(self, bands: list[float]) -> None:
        """Set live vocal frequency band amplitudes (each 0.0 to 1.0)."""
        if bands:
            self._audio_bands = [max(0.0, min(1.0, float(b))) for b in bands]
            self._audio_level = max(self._audio_bands)

    def set_audio_level(self, level: float) -> None:
        """Set live vocal audio level (0.0 to 1.0) to modulate 60 FPS waveform."""
        clamped = max(0.0, min(1.0, float(level)))
        self._audio_level = clamped
        self._audio_bands = [clamped] * self.NUM_RECORDING_BARS

    # -------------------------------------------------------------------------
    # Geometry & Animation Callbacks
    # -------------------------------------------------------------------------

    def _on_morph_frame(self, value: object) -> None:
        """Callback on each spring animation frame to update size and position."""
        if not isinstance(value, QSizeF):
            return
        self._current_w = value.width()
        self._current_h = value.height()
        self._update_geometry()
        self.update()

    def _on_waveform_tick(self) -> None:
        """Advance the 10-bar live vocal waveform at 60 FPS (16 ms) up to 22 px."""
        target_level = self._audio_level
        if target_level > self._smoothed_level:
            self._smoothed_level += (target_level - self._smoothed_level) * 0.24
        else:
            self._smoothed_level += (target_level - self._smoothed_level) * 0.12

        if self._smoothed_level > 0.01:
            self._wave_phase = (self._wave_phase + 0.18) % (2.0 * math.pi)
        else:
            self._wave_phase = 0.0

        # Symmetrical center-outward bell curve weights for 10 bars (bars 4 & 5 peak)
        bell = [0.25, 0.45, 0.68, 0.88, 1.0, 1.0, 0.88, 0.68, 0.45, 0.25]

        for i in range(self.NUM_RECORDING_BARS):
            sine_mod = 1.0 + 0.18 * math.sin(self._wave_phase - abs(i - 4.5) * 0.55)
            target_h = 2.0 + 20.0 * self._smoothed_level * bell[i] * sine_mod

            current_h = self._bar_heights[i]
            current_h += (target_h - current_h) * 0.28
            if current_h < 2.05:
                current_h = 2.0

            self._bar_heights[i] = max(2.0, min(22.0, current_h))

        self.update()

    def _on_processing_tick(self) -> None:
        """Advance the sequential pulsing dot phase in Processing state."""
        self._processing_phase = (self._processing_phase + 1) % 3
        self.update()

    def _update_geometry(self) -> None:
        """Position overlay at horizontal center, 12 px above bottom of primary screen."""
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.geometry()

        win_w = int(self._current_w + 2 * self.PADDING)
        win_h = int(self._current_h + 2 * self.PADDING)
        x = int(geo.x() + (geo.width() - win_w) / 2)
        y = int(geo.y() + geo.height() - self.BOTTOM_INSET - self.PADDING - self._current_h)
        self.setGeometry(x, y, win_w, win_h)

    # -------------------------------------------------------------------------
    # macOS Window Configuration
    # -------------------------------------------------------------------------

    def showEvent(self, event) -> None:  # type: ignore[override]
        """Configure native macOS NSWindow attributes when shown."""
        super().showEvent(event)
        self._configure_macos_window()

    def _configure_macos_window(self) -> None:
        """Configure native macOS NSWindow so the pill stays visible and non-activating."""
        if QApplication.platformName() != "cocoa":
            return
        try:
            import AppKit
            import objc  # type: ignore[import-not-found]

            activation_policy_accessory = getattr(AppKit, "NSApplicationActivationPolicyAccessory", 1)
            AppKit.NSApp.setActivationPolicy_(activation_policy_accessory)  # type: ignore[attr-defined]

            ns_floating_level = getattr(AppKit, "NSFloatingWindowLevel", 3)
            can_join_all_spaces = getattr(AppKit, "NSWindowCollectionBehaviorCanJoinAllSpaces", 1 << 0)
            stationary = getattr(AppKit, "NSWindowCollectionBehaviorStationary", 1 << 4)
            full_screen_aux = getattr(AppKit, "NSWindowCollectionBehaviorFullScreenAuxiliary", 1 << 8)
            non_activating_panel = getattr(AppKit, "NSWindowStyleMaskNonactivatingPanel", 1 << 7)

            objc_object = getattr(objc, "objc_object", None)
            ns_view = objc_object(c_void_p=self.winId()) if objc_object is not None else None
            ns_window = ns_view.window() if ns_view is not None else None
            if ns_window is not None:
                ns_window.setHidesOnDeactivate_(False)
                ns_window.setLevel_(ns_floating_level)
                ns_window.setStyleMask_(ns_window.styleMask() | non_activating_panel)
                ns_window.setCollectionBehavior_(
                    can_join_all_spaces | full_screen_aux | stationary
                )
        except Exception as exc:
            print(f"[{config.APP_NAME}] Notice configuring macOS window: {exc}", flush=True)

    # -------------------------------------------------------------------------
    # Painting
    # -------------------------------------------------------------------------

    def paintEvent(self, event) -> None:  # type: ignore[override]
        """Paint the Dictation Pill capsule, rim glow, border, and inner controls."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        pill_rect = QRectF(self.PADDING, self.PADDING, self._current_w, self._current_h)
        corner_radius = self._current_h / 2.0
        is_menu_layout = self._is_menu_layout()
        is_minimal_idle = self._state == PillState.IDLE and not is_menu_layout

        # 1. Drop shadow & subtle white rim glow in active/menu states; none in minimal IDLE
        if not is_minimal_idle:
            self._paint_shadow(painter, pill_rect, corner_radius)
            self._paint_rim_glow(painter, pill_rect, corner_radius)

        # 2. Pill capsule fill: solid #0A0A0A
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(self.COLOR_PILL_BG))
        painter.drawRoundedRect(pill_rect, corner_radius, corner_radius)

        # 3. Crisp 1.2 px inside white border
        border_alpha = int(255 * 0.45) if is_minimal_idle else int(255 * 0.62)
        painter.setPen(QPen(QColor(255, 255, 255, border_alpha), 1.2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        inset_rect = pill_rect.adjusted(0.6, 0.6, -0.6, -0.6)
        painter.drawRoundedRect(
            inset_rect,
            max(0.0, corner_radius - 0.6),
            max(0.0, corner_radius - 0.6),
        )

        # 4. State-specific interior controls
        if is_minimal_idle:
            return
        if is_menu_layout:
            self._paint_menu_contents(painter, pill_rect)
        elif self._state in (PillState.LISTENING, PillState.SPEAKING):
            self._paint_recording_contents(painter, pill_rect)
        elif self._state == PillState.COLLAPSING:
            self._paint_collapsing_contents(painter, pill_rect)
        elif self._state == PillState.PROCESSING:
            self._paint_processing_contents(painter, pill_rect)

    def _paint_rim_glow(self, painter: QPainter, pill_rect: QRectF, radius: float) -> None:
        """Paint tight soft white halo passes around the dark capsule."""
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        for spread, alpha in ((3.0, 22), (2.0, 30), (1.0, 42)):
            painter.setBrush(QColor(255, 255, 255, alpha))
            glow_rect = pill_rect.adjusted(-spread, -spread, spread, spread)
            painter.drawRoundedRect(glow_rect, radius + spread, radius + spread)
        painter.restore()

    def _paint_shadow(self, painter: QPainter, pill_rect: QRectF, radius: float) -> None:
        """Paint soft elevation shadow beneath the pill."""
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        blur_steps = 8
        dy = 3.0
        for i in range(blur_steps, 0, -1):
            progress = i / blur_steps
            alpha = int(255 * 0.20 * (1.0 - progress) ** 2 / blur_steps * 2.8)
            if alpha <= 0:
                continue
            painter.setBrush(QColor(0, 0, 0, alpha))
            spread = float(i) * 0.85
            shadow_rect = pill_rect.adjusted(-spread, -spread + dy, spread, spread + dy)
            painter.drawRoundedRect(shadow_rect, radius + spread, radius + spread)
        painter.restore()

    def _paint_recording_contents(self, painter: QPainter, pill_rect: QRectF) -> None:
        """Render Cancel (×), 10-bar live waveform, and Stop (■) in 134 x 40 px capsule."""
        if pill_rect.width() < 90.0:
            return

        cy = pill_rect.center().y()

        # Left: 24 x 24 px dark grey Cancel button
        cancel_center = QPointF(pill_rect.left() + 8.0 + 12.0, cy)
        self._paint_cancel_button(painter, cancel_center, size=24.0, opacity=1.0)

        # Center: 10-bar 60 FPS live waveform (47 px total width)
        wave_left = pill_rect.center().x() - 47.0 / 2.0
        self._paint_waveform(painter, wave_left, cy, heights=self._bar_heights)

        # Right: 24 x 24 px coral-red Stop button
        stop_center = QPointF(pill_rect.right() - 8.0 - 12.0, cy)
        self._paint_stop_button(painter, stop_center, size=24.0, opacity=1.0)

    def _paint_collapsing_contents(self, painter: QPainter, pill_rect: QRectF) -> None:
        """Render 4 px shrunk edge dots and flat 10-bar waveform in 104 x 30 px capsule."""
        cy = pill_rect.center().y()

        cancel_center = QPointF(pill_rect.left() + 10.0 + 2.0, cy)
        self._paint_cancel_button(painter, cancel_center, size=4.0, opacity=0.25)

        wave_left = pill_rect.center().x() - 47.0 / 2.0
        self._paint_waveform(painter, wave_left, cy, heights=self.RECORDING_WAVE_FLAT)

        stop_center = QPointF(pill_rect.right() - 10.0 - 2.0, cy)
        self._paint_stop_button(painter, stop_center, size=4.0, opacity=0.25)

    def _paint_processing_contents(self, painter: QPainter, pill_rect: QRectF) -> None:
        """Render flat 10-bar waveform and 3 sequential pulsing dots centered in 92 x 28 px."""
        cy = pill_rect.center().y()
        # 47 px waveform + 7 px gap + 18 px dots = 72 px total
        start_x = pill_rect.center().x() - 36.0
        self._paint_waveform(painter, start_x, cy, heights=self.RECORDING_WAVE_FLAT)

        dots_start_x = start_x + 47.0 + 7.0
        for i in range(3):
            dot_center = QPointF(dots_start_x + 2.0 + i * 7.0, cy)
            is_active = i == self._processing_phase
            color = self.COLOR_WHITE if is_active else self.COLOR_DOT_INACTIVE
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(color))
            painter.drawEllipse(dot_center, 2.0, 2.0)

    def _paint_menu_contents(self, painter: QPainter, pill_rect: QRectF) -> None:
        """Render S | 7-bar wave + coral dot | ↺ | ••• quick-menu capsule (168 x 38 px)."""
        if pill_rect.width() < 120.0:
            return

        cy = pill_rect.center().y()
        left = pill_rect.left()

        # S logo mark
        self._paint_logo_mark(painter, QRectF(left + 15.0, cy - 8.0, 16.0, 16.0))

        # 7-bar flat wave
        self._paint_waveform(painter, left + 41.0, cy, heights=self.MENU_WAVE_FLAT)

        # Coral status dot (#F0605D)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(self.COLOR_STOP_RED))
        painter.drawEllipse(QPointF(left + 83.0, cy), 3.0, 3.0)

        # Subtle 1 px vertical divider
        div_x = left + self.DIVIDER_OFFSET_X
        painter.setPen(QPen(self.COLOR_DIVIDER, 1.0))
        painter.drawLine(QPointF(div_x, cy - 9.0), QPointF(div_x, cy + 9.0))

        # History icon button
        hist_center = QPointF(left + self.HISTORY_CENTER_X, cy)
        if self._hover_zone == "history":
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(self.COLOR_HOVER_BG))
            painter.drawEllipse(hist_center, 12.0, 12.0)
        self._paint_history_icon(painter, hist_center)

        # More (•••) icon button
        more_center = QPointF(left + self.MORE_CENTER_X, cy)
        if self._hover_zone == "more":
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(self.COLOR_HOVER_BG))
            painter.drawEllipse(more_center, 12.0, 12.0)
        self._paint_more_icon(painter, more_center)

    def _paint_cancel_button(self, painter: QPainter, center: QPointF, size: float, opacity: float) -> None:
        """Paint dark grey Cancel circle button or shrunk dot."""
        painter.save()
        radius = size / 2.0
        face_color = QColor(self.COLOR_CANCEL_BG)
        face_color.setAlpha(int(face_color.alpha() * opacity))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(face_color))
        painter.drawEllipse(center, radius, radius)

        if size >= 16.0:
            painter.setPen(QPen(self.COLOR_WHITE, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            r = 3.5
            painter.drawLine(QPointF(center.x() - r, center.y() - r), QPointF(center.x() + r, center.y() + r))
            painter.drawLine(QPointF(center.x() - r, center.y() + r), QPointF(center.x() + r, center.y() - r))
        painter.restore()

    def _paint_stop_button(self, painter: QPainter, center: QPointF, size: float, opacity: float) -> None:
        """Paint coral-red Stop circle button with centered white rounded square."""
        painter.save()
        radius = size / 2.0
        face_color = QColor(self.COLOR_STOP_RED)
        face_color.setAlpha(int(255 * opacity))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(face_color))
        painter.drawEllipse(center, radius, radius)

        if size >= 16.0:
            sq = 7.5
            sq_rect = QRectF(center.x() - sq / 2.0, center.y() - sq / 2.0, sq, sq)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(self.COLOR_WHITE))
            painter.drawRoundedRect(sq_rect, 1.5, 1.5)
        painter.restore()

    def _paint_logo_mark(self, painter: QPainter, rect: QRectF) -> None:
        """Draw the white Spokn S mark from logo.png or fallback vector glyph."""
        if self._logo_image is not None:
            painter.drawImage(rect, self._logo_image)
            return

        painter.save()
        painter.setPen(self.COLOR_WHITE)
        painter.setFont(QFont("SF Pro Display", 13, QFont.Weight.Bold))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "S")
        painter.restore()

    def _paint_history_icon(self, painter: QPainter, center: QPointF) -> None:
        """Draw crisp counter-clockwise history clock icon."""
        painter.save()
        pen = QPen(self.COLOR_WHITE, 1.45, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        r = 6.0
        painter.drawArc(QRectF(center.x() - r, center.y() - r, r * 2.0, r * 2.0), 145 * 16, -290 * 16)

        arrow = QPainterPath()
        tip = QPointF(center.x() - 4.7, center.y() - 3.3)
        arrow.moveTo(tip.x() + 0.2, tip.y() - 3.1)
        arrow.lineTo(tip.x(), tip.y())
        arrow.lineTo(tip.x() + 3.1, tip.y() + 0.1)
        painter.drawPath(arrow)

        painter.drawLine(QPointF(center.x(), center.y() - 3.0), center)
        painter.drawLine(center, QPointF(center.x() + 2.3, center.y() + 1.5))
        painter.restore()

    def _paint_more_icon(self, painter: QPainter, center: QPointF) -> None:
        """Draw three horizontal ellipsis dots (•••)."""
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(self.COLOR_ICON_MUTED))
        for offset_x in (-4.8, 0.0, 4.8):
            painter.drawEllipse(QPointF(center.x() + offset_x, center.y()), 1.3, 1.3)
        painter.restore()

    def _paint_waveform(self, painter: QPainter, start_x: float, cy: float, heights: list[float]) -> None:
        """Paint vertical white waveform bars (2 px width, 3 px gap, 1 px radius)."""
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(self.COLOR_WHITE))

        bar_width = 2.0
        bar_gap = 3.0
        for i, h in enumerate(heights):
            x = start_x + i * (bar_width + bar_gap)
            y = cy - h / 2.0
            painter.drawRoundedRect(QRectF(x, y, bar_width, h), 1.0, 1.0)

        painter.restore()

    # -------------------------------------------------------------------------
    # Mouse Interaction & Hit-Testing
    # -------------------------------------------------------------------------

    def _menu_hit_zone(self, pos: QPointF, pill_rect: QRectF) -> str:
        """Classify cursor position inside the MENU capsule into left/history/more."""
        rel_x = pos.x() - pill_rect.left()
        if rel_x < self.DIVIDER_OFFSET_X:
            return "left"
        if rel_x < self.MENU_SPLIT_X:
            return "history"
        return "more"

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        """Update subtle hover highlight for History and More buttons in MENU layout."""
        pill_rect = QRectF(self.PADDING, self.PADDING, self._current_w, self._current_h)
        hover: str | None = None
        if self._is_menu_layout() and pill_rect.contains(event.position()):
            zone = self._menu_hit_zone(event.position(), pill_rect)
            if zone in ("history", "more"):
                hover = zone
        if hover != self._hover_zone:
            self._hover_zone = hover
            self.update()

    def leaveEvent(self, event: QEvent) -> None:  # type: ignore[override]
        """Clear hover highlight when pointer leaves the pill."""
        if self._hover_zone is not None:
            self._hover_zone = None
            self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        """Handle left and right mouse clicks on the pill without stealing focus."""
        pos = event.position()
        pill_rect = QRectF(self.PADDING, self.PADDING, self._current_w, self._current_h)
        if not pill_rect.contains(pos):
            return

        if event.button() == Qt.MouseButton.RightButton:
            self.menu_requested.emit(event.globalPosition().toPoint())
            return

        if event.button() != Qt.MouseButton.LeftButton:
            return

        if self._state == PillState.MENU:
            zone = self._menu_hit_zone(pos, pill_rect)
            if zone == "history":
                self.history_clicked.emit()
            elif zone == "more":
                self.menu_requested.emit(event.globalPosition().toPoint())
            else:
                self.menu_dismissed.emit()
            return

        if self._state == PillState.IDLE:
            if self._is_always_expanded():
                zone = self._menu_hit_zone(pos, pill_rect)
                if zone == "history":
                    self.history_clicked.emit()
                elif zone == "more":
                    self.menu_requested.emit(event.globalPosition().toPoint())
                else:
                    self.idle_clicked.emit()
            else:
                self.idle_clicked.emit()
            return

        if self._state in (PillState.LISTENING, PillState.SPEAKING):
            cy = pill_rect.center().y()
            cancel_center = QPointF(pill_rect.left() + 20.0, cy)
            stop_center = QPointF(pill_rect.right() - 20.0, cy)

            if (pos - cancel_center).manhattanLength() <= 18.0:
                self.cancel_clicked.emit()
            elif (pos - stop_center).manhattanLength() <= 18.0:
                self.stop_clicked.emit()


# -----------------------------------------------------------------------------
# Standalone Preview Mode
# -----------------------------------------------------------------------------

def main() -> None:
    """Launch standalone preview cycling through visual states."""
    app = QApplication.instance() or QApplication(sys.argv)

    overlay = DictationPillOverlay()
    overlay.show()

    signal.signal(signal.SIGINT, lambda *_: app.quit())

    sequence = [
        (PillState.IDLE, 1800, "1/6: IDLE (36 x 6 px)"),
        (PillState.LISTENING, 1800, "2/6: LISTENING (134 x 40 px)"),
        (PillState.SPEAKING, 2200, "3/6: SPEAKING (134 x 40 px, 10-bar waveform)"),
        (PillState.COLLAPSING, 220, "4/6: COLLAPSING -> auto PROCESSING"),
        (PillState.PROCESSING, 1800, "5/6: PROCESSING (pulsing dots)"),
        (PillState.MENU, 2200, "6/6: MENU (168 x 38 px quick-menu capsule)"),
    ]
    seq_idx = 0

    def step() -> None:
        nonlocal seq_idx
        state, duration, desc = sequence[seq_idx]
        print(f"[Spokn Preview] State: {desc}")
        overlay.set_state(state)
        seq_idx = (seq_idx + 1) % len(sequence)
        QTimer.singleShot(duration, step)

    overlay.idle_clicked.connect(lambda: print("[Spokn Preview] Clicked IDLE pill"))
    overlay.cancel_clicked.connect(lambda: print("[Spokn Preview] Clicked CANCEL button"))
    overlay.stop_clicked.connect(lambda: print("[Spokn Preview] Clicked STOP button"))
    overlay.history_clicked.connect(lambda: print("[Spokn Preview] Clicked HISTORY icon"))
    overlay.menu_requested.connect(lambda pt: print(f"[Spokn Preview] Menu requested at {pt}"))
    overlay.menu_dismissed.connect(lambda: print("[Spokn Preview] Menu dismissed"))

    QTimer.singleShot(500, step)

    sigint_timer = QTimer()
    sigint_timer.timeout.connect(lambda: None)
    sigint_timer.start(200)

    print("[Spokn Preview] Preview running. Press Ctrl+C in terminal to exit.")
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
