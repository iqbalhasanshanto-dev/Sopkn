"""
Spokn - Shared macOS Window, Logo, and UI Helpers

Single source of truth for:
- Cocoa NSWindow non-activating panel configuration and ordering
- Luminance-to-alpha extraction of the white Spokn S mark from logo.png
- Shared vector history icon drawing and Ollama status label formatting
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QApplication, QWidget

import config


def get_ns_window(widget: QWidget) -> Any | None:
    """Resolve the underlying Cocoa NSWindow for a Qt widget on macOS."""
    if QApplication.platformName() != "cocoa":
        return None
    try:
        import objc  # type: ignore[import-not-found]

        objc_object = getattr(objc, "objc_object", None)
        if objc_object is None:
            return None
        ns_view = objc_object(c_void_p=widget.winId())
        return ns_view.window() if ns_view is not None else None
    except Exception as exc:
        print(f"[{config.APP_NAME}] Warning resolving NSWindow: {exc}", flush=True)
        return None


def configure_nonactivating_panel(
    widget: QWidget,
    *,
    stationary: bool = False,
    set_accessory_policy: bool = False,
) -> bool:
    """Configure an NSWindow to join all Spaces and float without stealing focus."""
    if QApplication.platformName() != "cocoa":
        return False
    try:
        import AppKit

        if set_accessory_policy:
            activation_policy_accessory = getattr(
                AppKit, "NSApplicationActivationPolicyAccessory", 1
            )
            AppKit.NSApp.setActivationPolicy_(activation_policy_accessory)  # type: ignore[attr-defined]

        ns_window = get_ns_window(widget)
        if ns_window is None:
            return False

        ns_floating = getattr(AppKit, "NSFloatingWindowLevel", 3)
        non_activating = getattr(AppKit, "NSWindowStyleMaskNonactivatingPanel", 1 << 7)
        can_join_all_spaces = getattr(AppKit, "NSWindowCollectionBehaviorCanJoinAllSpaces", 1 << 0)
        full_screen_aux = getattr(AppKit, "NSWindowCollectionBehaviorFullScreenAuxiliary", 1 << 8)
        behavior = can_join_all_spaces | full_screen_aux
        if stationary:
            behavior |= getattr(AppKit, "NSWindowCollectionBehaviorStationary", 1 << 4)

        ns_window.setHidesOnDeactivate_(False)
        ns_window.setLevel_(ns_floating)
        ns_window.setStyleMask_(ns_window.styleMask() | non_activating)
        ns_window.setCollectionBehavior_(behavior)
        return True
    except Exception as exc:
        print(f"[{config.APP_NAME}] Warning configuring macOS panel: {exc}", flush=True)
        return False


def order_panel_front(widget: QWidget) -> bool:
    """Bring a non-activating panel to the front on the active Space without Space-jumping."""
    ns_window = get_ns_window(widget)
    if ns_window is None:
        return False
    try:
        ns_window.orderFrontRegardless()
        return True
    except Exception as exc:
        print(f"[{config.APP_NAME}] Warning ordering macOS panel front: {exc}", flush=True)
        return False


def extract_white_logo_mark(logo_path: Path) -> QImage | None:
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


def draw_history_icon(
    painter: QPainter,
    center: QPointF,
    color: QColor | str,
    *,
    radius: float = 6.0,
    pen_width: float = 1.45,
) -> None:
    """Draw the counter-clockwise history clock icon centered at `center`."""
    painter.save()
    pen = QPen(
        QColor(color),
        pen_width,
        Qt.PenStyle.SolidLine,
        Qt.PenCapStyle.RoundCap,
        Qt.PenJoinStyle.RoundJoin,
    )
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    painter.drawArc(
        QRectF(center.x() - radius, center.y() - radius, radius * 2.0, radius * 2.0),
        145 * 16,
        -290 * 16,
    )

    arrow = QPainterPath()
    tip = QPointF(center.x() - radius * 0.78, center.y() - radius * 0.54)
    arrow_len = radius * 0.52
    arrow.moveTo(tip.x() + 0.2, tip.y() - arrow_len)
    arrow.lineTo(tip.x(), tip.y())
    arrow.lineTo(tip.x() + arrow_len, tip.y() + 0.1)
    painter.drawPath(arrow)

    painter.drawLine(QPointF(center.x(), center.y() - radius * 0.48), center)
    painter.drawLine(center, QPointF(center.x() + radius * 0.38, center.y() + radius * 0.25))
    painter.restore()


def format_postprocess_label(mode: str) -> str:
    """Format the shared post-processing mode label for popover and clipboard UI."""
    labels = {
        "off": "Mode: Off (Raw)",
        "clean": "Mode: Clean (Instant)",
        "smart": "Mode: Smart Format (Ollama)",
    }
    return labels.get((mode or "").strip().lower(), "Mode: Clean (Instant)")
