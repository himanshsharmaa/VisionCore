"""
Live Video Overlay HUD Renderer for VisionCore.

Renders optical telemetry annotations harmonized with the #0A0C0E console palette:
- Subtle danger-zone roadway corridor
- 10-frame fading motion trails behind tracked objects
- Thin 1px bounding frames with precision corner brackets
  (Emerald for VRUs, Slate-Ice for Vehicles, Amber + trajectory vector for Near-Misses,
   Crimson + animated outer corner reticle for Accidents)
- Dark translucent label pills with speed readouts and crimson FAULTY callout
- Minimal translucent top telemetry strip
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from visioncore.viva.risk_engine import FrameSafetyAssessment, Track

# BGR Colors aligned with #0A0C0E / #10B981 / #38BDF8 / #F59E0B / #EF4444
COLOR_VRU_NORMAL = (129, 185, 16)  # Emerald #10B981
COLOR_VEH_NORMAL = (232, 200, 148)  # Slate/Ice
COLOR_NEAR_MISS = (11, 158, 245)  # Amber #F59E0B
COLOR_ACCIDENT = (68, 68, 239)  # Crimson #EF4444
COLOR_SAFE_BADGE = (129, 185, 16)
COLOR_OPTICAL = (248, 189, 56)  # Optical #38BDF8
COLOR_DARK_BG = (14, 12, 10)  # Matte #0A0C0E
COLOR_TEXT = (249, 245, 241)  # #F1F5F9
COLOR_MUTED = (184, 163, 148)  # #94A3B8


def _draw_label_pill(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int] = COLOR_TEXT,
    font_scale: float = 0.45,
    thickness: int = 1,
    translucent: bool = True,
    accent_color: tuple[int, int, int] | None = None,
) -> None:
    """Draw a compact label pill anchored above a bounding box."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 7, 4
    strip_w = 3 if accent_color is not None else 0
    box_w = tw + pad_x * 2 + strip_w
    box_h = th + baseline + pad_y * 2

    h, w = canvas.shape[:2]
    rx1 = max(0, min(x, w - box_w))
    ry2 = max(box_h, y)
    ry1 = ry2 - box_h
    rx2 = rx1 + box_w

    if translucent:
        roi = canvas[ry1:ry2, rx1:rx2]
        if roi.size > 0:
            backdrop = np.full_like(roi, bg_color)
            cv2.addWeighted(backdrop, 0.80, roi, 0.20, 0.0, roi)
        border_col = accent_color or COLOR_MUTED
        cv2.rectangle(canvas, (rx1, ry1), (rx2 - 1, ry2 - 1), border_col, 1, cv2.LINE_AA)
        if accent_color is not None:
            cv2.rectangle(canvas, (rx1, ry1), (rx1 + strip_w, ry2 - 1), accent_color, -1)
    else:
        cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), bg_color, -1)

    cv2.putText(
        canvas,
        text,
        (rx1 + pad_x + strip_w, ry2 - baseline - pad_y + 1),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def _draw_fading_trail(
    canvas: np.ndarray,
    track: Track,
    base_color: tuple[int, int, int],
    max_points: int = 10,
) -> None:
    """Draw a 10-frame fading motion trail behind a tracked object's center."""
    pts = list(track.history)[-max_points:]
    if len(pts) < 2:
        return

    n = len(pts)
    for idx in range(1, n):
        p0 = (int(round(pts[idx - 1].cx)), int(round(pts[idx - 1].cy)))
        p1 = (int(round(pts[idx].cx)), int(round(pts[idx].cy)))
        alpha = idx / float(n - 1)
        seg_color = (
            int(base_color[0] * (0.25 + 0.75 * alpha)),
            int(base_color[1] * (0.25 + 0.75 * alpha)),
            int(base_color[2] * (0.25 + 0.75 * alpha)),
        )
        thick = 1 if alpha < 0.6 else 2
        cv2.line(canvas, p0, p1, seg_color, thick, cv2.LINE_AA)

    head = (int(round(pts[-1].cx)), int(round(pts[-1].cy)))
    cv2.circle(canvas, head, 3, base_color, -1, cv2.LINE_AA)


def _draw_velocity_arrow(
    canvas: np.ndarray,
    track: Track,
    color: tuple[int, int, int],
    horizon_sec: float = 1.2,
) -> None:
    """Draw projected forward trajectory vector for elevated-risk tracks."""
    h, w = canvas.shape[:2]
    cx, cy = track.center
    dx = track.vx * horizon_sec
    dy = track.vy * horizon_sec
    mag = math.hypot(dx, dy)
    if mag < 6.0:
        return
    max_len = min(w, h) * 0.35
    if mag > max_len:
        scale = max_len / mag
        dx *= scale
        dy *= scale

    start = (int(round(cx)), int(round(cy)))
    end = (
        int(max(4, min(w - 4, round(cx + dx)))),
        int(max(4, min(h - 4, round(cy + dy)))),
    )
    cv2.arrowedLine(canvas, start, end, color, 2, cv2.LINE_AA, tipLength=0.25)


def _draw_corner_brackets(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    thickness: int = 2,
    ratio: float = 0.22,
) -> None:
    """Draw precision optical corner brackets around a bounding rectangle."""
    bw = max(8, x2 - x1)
    bh = max(8, y2 - y1)
    ln = max(8, int(min(bw, bh) * ratio))
    cv2.line(canvas, (x1, y1), (x1 + ln, y1), color, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x1, y1), (x1, y1 + ln), color, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x2, y1), (x2 - ln, y1), color, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x2, y1), (x2, y1 + ln), color, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x1, y2), (x1 + ln, y2), color, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x1, y2), (x1, y2 - ln), color, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x2, y2), (x2 - ln, y2), color, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x2, y2), (x2, y2 - ln), color, thickness, cv2.LINE_AA)


def render_overlay_frame(
    frame_bgr: np.ndarray,
    assessment: FrameSafetyAssessment,
    fps_display: float = 0.0,
    show_speeds: bool = True,
) -> np.ndarray:
    """Render harmonized VisionCore optical telemetry HUD onto a BGR frame copy."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    ui_scale = max(0.75, min(1.25, w / 960.0))

    # 1. Subtle danger-zone roadway corridor
    if assessment.danger_zone_px:
        zone_pts = np.array(assessment.danger_zone_px, dtype=np.int32)
        zone_overlay = canvas.copy()
        zone_fill = (
            (32, 26, 20)
            if assessment.status == "SAFE"
            else ((15, 48, 82) if assessment.status == "NEAR_MISS" else (24, 24, 88))
        )
        cv2.fillPoly(zone_overlay, [zone_pts], zone_fill)
        cv2.addWeighted(zone_overlay, 0.12, canvas, 0.88, 0.0, canvas)
        edge_col = (
            (110, 128, 148)
            if assessment.status == "SAFE"
            else (COLOR_NEAR_MISS if assessment.status == "NEAR_MISS" else COLOR_ACCIDENT)
        )
        cv2.polylines(canvas, [zone_pts], True, edge_col, 1, cv2.LINE_AA)

    accident_ids: set[int] = set()
    for a in assessment.accidents:
        accident_ids.update(a.track_ids)

    near_miss_ids: set[int] = set()
    for nm in assessment.near_misses:
        near_miss_ids.update(nm.track_ids)
    near_miss_ids -= accident_ids

    track_map: dict[int, Track] = {tr.track_id: tr for tr in assessment.tracks}
    track_speeds = getattr(assessment, "track_speeds_kmh", {}) or {}
    active_fault = getattr(assessment, "active_fault", None)
    faulty_tag = active_fault.faulty_party if active_fault is not None else ""

    # 2. Motion trails + hairline 1.5px frames + precision corner brackets + translucent pills
    for tr in assessment.tracks:
        if tr.track_id in accident_ids:
            box_color = COLOR_ACCIDENT
            bracket_thick = 3
        elif tr.track_id in near_miss_ids:
            box_color = COLOR_NEAR_MISS
            bracket_thick = 2
        elif tr.category == "VRU":
            box_color = COLOR_VRU_NORMAL
            bracket_thick = 2
        else:
            box_color = COLOR_VEH_NORMAL
            bracket_thick = 2

        _draw_fading_trail(canvas, tr, box_color, max_points=10)

        x1, y1, x2, y2 = (int(round(v)) for v in tr.bbox_xyxy)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 1, cv2.LINE_AA)
        _draw_corner_brackets(
            canvas,
            x1,
            y1,
            x2,
            y2,
            box_color,
            thickness=bracket_thick,
            ratio=0.18,
        )

        if tr.track_id in accident_ids:
            pad = 5 + (assessment.frame_idx % 3) * 2
            _draw_corner_brackets(
                canvas,
                max(0, x1 - pad),
                max(0, y1 - pad),
                min(w - 1, x2 + pad),
                min(h - 1, y2 + pad),
                COLOR_ACCIDENT,
                thickness=2,
                ratio=0.20,
            )

        if tr.track_id in near_miss_ids or tr.track_id in accident_ids:
            _draw_velocity_arrow(canvas, tr, box_color, horizon_sec=1.2)

        spd = track_speeds.get(tr.track_id)
        if show_speeds and spd is not None and (tr.category == "VEHICLE" or spd >= 3.0):
            tag = f"{tr.tag} | {spd:.0f} km/h"
        else:
            tag = f"{tr.tag}"

        _draw_label_pill(
            canvas,
            tag,
            x1,
            y1,
            bg_color=COLOR_DARK_BG,
            text_color=COLOR_TEXT,
            font_scale=0.43 * ui_scale,
            thickness=1,
            translucent=True,
            accent_color=box_color,
        )

        if (
            faulty_tag
            and tr.tag == faulty_tag
            and (tr.track_id in accident_ids or tr.track_id in near_miss_ids)
        ):
            _draw_label_pill(
                canvas,
                f"FAULTY: {tr.tag}",
                x1,
                min(h - 4, y2 + 22),
                bg_color=COLOR_ACCIDENT,
                text_color=(255, 255, 255),
                font_scale=0.44 * ui_scale,
                thickness=1,
                translucent=False,
            )

    # 3. Pair interaction connectors & risk callouts
    for nm in assessment.near_misses:
        if len(nm.track_ids) == 2 and all(tid in track_map for tid in nm.track_ids):
            t1, t2 = track_map[nm.track_ids[0]], track_map[nm.track_ids[1]]
            p1 = (int(round(t1.center[0])), int(round(t1.center[1])))
            p2 = (int(round(t2.center[0])), int(round(t2.center[1])))
            cv2.line(canvas, p1, p2, COLOR_NEAR_MISS, 1, cv2.LINE_AA)
            mid_x, mid_y = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
            ttc_txt = (
                f"NEAR-MISS TTC {nm.min_ttc_sec:.1f}s"
                if nm.min_ttc_sec is not None
                else "NEAR-MISS"
            )
            _draw_label_pill(
                canvas,
                ttc_txt,
                mid_x - 50,
                mid_y,
                bg_color=COLOR_DARK_BG,
                text_color=COLOR_NEAR_MISS,
                font_scale=0.43 * ui_scale,
                thickness=1,
                translucent=True,
                accent_color=COLOR_NEAR_MISS,
            )

    for acc in assessment.accidents:
        if len(acc.track_ids) == 2 and all(tid in track_map for tid in acc.track_ids):
            t1, t2 = track_map[acc.track_ids[0]], track_map[acc.track_ids[1]]
            p1 = (int(round(t1.center[0])), int(round(t1.center[1])))
            p2 = (int(round(t2.center[0])), int(round(t2.center[1])))
            cv2.line(canvas, p1, p2, COLOR_ACCIDENT, 2, cv2.LINE_AA)
            mid_x, mid_y = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
            cv2.circle(canvas, (mid_x, mid_y), 11, COLOR_ACCIDENT, 2, cv2.LINE_AA)
            _draw_label_pill(
                canvas,
                f"ACCIDENT IoU {acc.overlap_iou:.2f}",
                mid_x - 60,
                mid_y - 12,
                bg_color=COLOR_ACCIDENT,
                text_color=(255, 255, 255),
                font_scale=0.46 * ui_scale,
                thickness=1,
                translucent=False,
            )

    # 4. Precision outer reticle flash on ACCIDENT or warning edge on NEAR_MISS
    bar_h = max(38, int(round(40 * ui_scale)))
    if assessment.status == "ACCIDENT":
        pulse = 0.5 + 0.5 * math.sin(assessment.frame_idx * 0.65)
        border_px = int(round(3 + 4 * pulse))
        cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), COLOR_ACCIDENT, border_px)
        _draw_corner_brackets(
            canvas, 8, bar_h + 6, w - 9, h - 9, COLOR_ACCIDENT, thickness=3, ratio=0.08
        )
        objs = (
            ", ".join(assessment.accidents[0].involved_objects)
            if assessment.accidents
            else "collision"
        )
        fault_info = f" | FAULTY: {faulty_tag.upper()}" if faulty_tag else ""
        banner_txt = f"[!] COLLISION: {objs.upper()}{fault_info}"
        _draw_label_pill(
            canvas,
            banner_txt,
            max(12, w // 2 - min(w // 3, len(banner_txt) * 5)),
            max(bar_h + 28, h - 22),
            bg_color=COLOR_ACCIDENT,
            text_color=(255, 255, 255),
            font_scale=0.50 * ui_scale,
            thickness=1,
            translucent=False,
        )
    elif assessment.status == "NEAR_MISS":
        cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), COLOR_NEAR_MISS, 2)
        if assessment.near_misses:
            nm0 = assessment.near_misses[0]
            objs = ", ".join(nm0.involved_objects)
            ttc_part = f"TTC {nm0.min_ttc_sec:.2f}s" if nm0.min_ttc_sec is not None else "RISK"
            banner_txt = f"NEAR-MISS: {objs.upper()} ({ttc_part})"
        else:
            banner_txt = "NEAR-MISS RISK"
        _draw_label_pill(
            canvas,
            banner_txt,
            max(12, w // 2 - min(w // 3, len(banner_txt) * 5)),
            max(bar_h + 28, h - 22),
            bg_color=COLOR_DARK_BG,
            text_color=COLOR_NEAR_MISS,
            font_scale=0.47 * ui_scale,
            thickness=1,
            translucent=True,
            accent_color=COLOR_NEAR_MISS,
        )

    # 5. Minimal translucent optical telemetry top strip (#0A0C0E)
    hud_overlay = canvas.copy()
    cv2.rectangle(hud_overlay, (0, 0), (w, bar_h), COLOR_DARK_BG, -1)
    cv2.addWeighted(hud_overlay, 0.82, canvas, 0.18, 0.0, canvas)
    cv2.line(canvas, (0, bar_h), (w, bar_h), (48, 54, 62), 1)

    if assessment.status == "ACCIDENT":
        status_label = "ACCIDENT"
        status_col = COLOR_ACCIDENT
        status_txt_col = (255, 255, 255)
    elif assessment.status == "NEAR_MISS":
        status_label = "NEAR-MISS"
        status_col = COLOR_NEAR_MISS
        status_txt_col = (10, 12, 14)
    else:
        status_label = "SAFE"
        status_col = COLOR_SAFE_BADGE
        status_txt_col = (10, 12, 14)

    font = cv2.FONT_HERSHEY_SIMPLEX
    badge_font_scale = 0.45 * ui_scale
    (stw, sth), _ = cv2.getTextSize(status_label, font, badge_font_scale, 1)
    pill_x1, pill_y1 = 10, 7
    pill_x2 = pill_x1 + stw + 16
    pill_y2 = bar_h - 7
    cv2.rectangle(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), status_col, -1)
    cv2.putText(
        canvas,
        status_label,
        (pill_x1 + 8, (pill_y1 + pill_y2 + sth) // 2 - 1),
        font,
        badge_font_scale,
        status_txt_col,
        1,
        cv2.LINE_AA,
    )

    mins = int(assessment.timestamp_sec // 60)
    secs = assessment.timestamp_sec % 60.0
    time_str = f"T+{mins:02d}:{secs:04.1f}"
    max_spd = float(getattr(assessment, "max_scene_speed_kmh", 0.0) or 0.0)
    telemetry = (
        f"VISIONCORE OPTICS | {time_str} | {fps_display:.1f} FPS | "
        f"MAX {max_spd:.0f} KM/H | VRU {assessment.vru_count} VEH {assessment.vehicle_count} | {status_label}"
    )
    tel_scale = 0.41 * ui_scale
    (ttw, tth), _ = cv2.getTextSize(telemetry, font, tel_scale, 1)
    avail_w = w - pill_x2 - 20
    if ttw > avail_w and ttw > 0:
        tel_scale *= avail_w / float(ttw)
        (ttw, tth), _ = cv2.getTextSize(telemetry, font, tel_scale, 1)

    tel_x = max(pill_x2 + 12, w - ttw - 14)
    tel_y = (bar_h + tth) // 2
    cv2.putText(
        canvas,
        telemetry,
        (tel_x, tel_y),
        font,
        tel_scale,
        COLOR_TEXT,
        1,
        cv2.LINE_AA,
    )

    return canvas
