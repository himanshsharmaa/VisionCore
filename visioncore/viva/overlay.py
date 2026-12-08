"""
Live Video Overlay HUD Renderer for VisionCore Portable Viva Mode.

Draws crisp OpenCV annotations directly onto frames:
- Subtle danger-zone roadway corridor
- 10-frame fading motion trails behind tracked objects
- Color-coded bounding boxes: Green (VRU), Cyan (Vehicle), Amber (Near-Miss + velocity arrows),
  Red (Accident + pulsing red frame border)
- Semi-transparent dark top HUD bar showing status, video time, FPS, VRUs, Vehicles, and Risk Score
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from visioncore.viva.risk_engine import FrameSafetyAssessment, Track

# BGR Colors
COLOR_VRU_NORMAL = (85, 220, 95)  # Green
COLOR_VEH_NORMAL = (235, 200, 40)  # Cyan
COLOR_NEAR_MISS = (0, 180, 255)  # Amber
COLOR_ACCIDENT = (45, 45, 255)  # Red
COLOR_SAFE_BADGE = (70, 210, 100)
COLOR_DARK_BG = (14, 18, 28)
COLOR_TEXT = (242, 246, 252)
COLOR_MUTED = (170, 182, 200)


def _draw_label_pill(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int] = (15, 18, 25),
    font_scale: float = 0.48,
    thickness: int = 1,
) -> None:
    """Draw a high-contrast label badge anchored above (or inside top of) a bounding box."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 6, 4
    box_w = tw + pad_x * 2
    box_h = th + baseline + pad_y * 2

    h, w = canvas.shape[:2]
    rx1 = max(0, min(x, w - box_w))
    ry2 = max(box_h, y)
    ry1 = ry2 - box_h
    rx2 = rx1 + box_w

    cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), bg_color, -1)
    cv2.putText(
        canvas,
        text,
        (rx1 + pad_x, ry2 - baseline - pad_y + 1),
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
        thick = 1 if alpha < 0.5 else 2
        cv2.line(canvas, p0, p1, seg_color, thick, cv2.LINE_AA)

    head = (int(round(pts[-1].cx)), int(round(pts[-1].cy)))
    cv2.circle(canvas, head, 3, base_color, -1, cv2.LINE_AA)


def _draw_velocity_arrow(
    canvas: np.ndarray,
    track: Track,
    color: tuple[int, int, int],
    horizon_sec: float = 1.2,
) -> None:
    """Draw predicted forward trajectory arrow for elevated-risk tracks."""
    h, w = canvas.shape[:2]
    cx, cy = track.center
    dx = track.vx * horizon_sec
    dy = track.vy * horizon_sec
    mag = math.hypot(dx, dy)
    if mag < 6.0:
        return
    # Clamp arrow length so it never shoots absurdly off-screen on single-frame jitter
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
    thickness: int = 3,
    ratio: float = 0.22,
) -> None:
    """Draw animated corner target brackets around collision/faulty bounding boxes."""
    bw = max(8, x2 - x1)
    bh = max(8, y2 - y1)
    ln = max(10, int(min(bw, bh) * ratio))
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
    """
    Render full VisionCore Portable Viva HUD overlay onto a BGR frame copy.
    """
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    ui_scale = max(0.75, min(1.25, w / 960.0))

    # 1. Subtle danger-zone roadway corridor
    if assessment.danger_zone_px:
        zone_pts = np.array(assessment.danger_zone_px, dtype=np.int32)
        zone_overlay = canvas.copy()
        zone_fill = (
            (30, 50, 85)
            if assessment.status == "SAFE"
            else ((15, 55, 95) if assessment.status == "NEAR_MISS" else (20, 20, 95))
        )
        cv2.fillPoly(zone_overlay, [zone_pts], zone_fill)
        cv2.addWeighted(zone_overlay, 0.14, canvas, 0.86, 0.0, canvas)
        edge_col = (
            (120, 150, 190)
            if assessment.status == "SAFE"
            else (COLOR_NEAR_MISS if assessment.status == "NEAR_MISS" else COLOR_ACCIDENT)
        )
        cv2.polylines(canvas, [zone_pts], True, edge_col, 1, cv2.LINE_AA)

    # Identify involved track IDs per tier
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

    # 2. 10-frame fading trails + bounding boxes + velocity arrows + est. speed
    for tr in assessment.tracks:
        if tr.track_id in accident_ids:
            box_color = COLOR_ACCIDENT
            thickness = 4
            label_text_col = (255, 255, 255)
        elif tr.track_id in near_miss_ids:
            box_color = COLOR_NEAR_MISS
            thickness = 3
            label_text_col = (15, 18, 25)
        elif tr.category == "VRU":
            box_color = COLOR_VRU_NORMAL
            thickness = 2
            label_text_col = (15, 18, 25)
        else:
            box_color = COLOR_VEH_NORMAL
            thickness = 2
            label_text_col = (15, 18, 25)

        _draw_fading_trail(canvas, tr, box_color, max_points=10)

        x1, y1, x2, y2 = (int(round(v)) for v in tr.bbox_xyxy)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, thickness, cv2.LINE_AA)

        if tr.track_id in accident_ids:
            pad = 4 + (assessment.frame_idx % 3) * 2
            _draw_corner_brackets(
                canvas,
                max(0, x1 - pad),
                max(0, y1 - pad),
                min(w - 1, x2 + pad),
                min(h - 1, y2 + pad),
                COLOR_ACCIDENT,
                thickness=3,
            )

        if tr.track_id in near_miss_ids or tr.track_id in accident_ids:
            _draw_velocity_arrow(canvas, tr, box_color, horizon_sec=1.2)

        spd = track_speeds.get(tr.track_id)
        if show_speeds and spd is not None and (tr.category == "VEHICLE" or spd >= 3.0):
            tag = f"{tr.tag} | {spd:.0f} km/h"
        else:
            tag = f"{tr.tag} ({tr.confidence:.2f})"
        _draw_label_pill(
            canvas,
            tag,
            x1,
            y1,
            bg_color=box_color,
            text_color=label_text_col,
            font_scale=0.45 * ui_scale,
            thickness=1,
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
                font_scale=0.46 * ui_scale,
                thickness=2,
            )

    # 3. Pair interaction connectors & badges (Near-Miss / Accident)
    for nm in assessment.near_misses:
        if len(nm.track_ids) == 2 and all(tid in track_map for tid in nm.track_ids):
            t1, t2 = track_map[nm.track_ids[0]], track_map[nm.track_ids[1]]
            p1 = (int(round(t1.center[0])), int(round(t1.center[1])))
            p2 = (int(round(t2.center[0])), int(round(t2.center[1])))
            cv2.line(canvas, p1, p2, COLOR_NEAR_MISS, 2, cv2.LINE_AA)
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
                bg_color=COLOR_NEAR_MISS,
                text_color=(15, 18, 25),
                font_scale=0.46 * ui_scale,
                thickness=1,
            )

    for acc in assessment.accidents:
        if len(acc.track_ids) == 2 and all(tid in track_map for tid in acc.track_ids):
            t1, t2 = track_map[acc.track_ids[0]], track_map[acc.track_ids[1]]
            p1 = (int(round(t1.center[0])), int(round(t1.center[1])))
            p2 = (int(round(t2.center[0])), int(round(t2.center[1])))
            cv2.line(canvas, p1, p2, COLOR_ACCIDENT, 3, cv2.LINE_AA)
            mid_x, mid_y = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
            cv2.circle(canvas, (mid_x, mid_y), 12, COLOR_ACCIDENT, 2, cv2.LINE_AA)
            _draw_label_pill(
                canvas,
                f"ACCIDENT IoU {acc.overlap_iou:.2f}",
                mid_x - 60,
                mid_y - 12,
                bg_color=COLOR_ACCIDENT,
                text_color=(255, 255, 255),
                font_scale=0.50 * ui_scale,
                thickness=2,
            )

    # 4. Pulsing Red Frame Border + Strobe Strip (ACCIDENT) or Amber Warning Border (NEAR_MISS)
    if assessment.status == "ACCIDENT":
        pulse = 0.5 + 0.5 * math.sin(assessment.frame_idx * 0.65)
        border_px = int(round(6 + 8 * pulse))
        cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), COLOR_ACCIDENT, border_px)
        # Animated crimson corner frame brackets + top strobe strip
        _draw_corner_brackets(canvas, 8, 52, w - 9, h - 9, COLOR_ACCIDENT, thickness=4, ratio=0.08)
        if assessment.frame_idx % 2 == 0:
            strobe = canvas.copy()
            cv2.rectangle(strobe, (0, 44), (w, 66), COLOR_ACCIDENT, -1)
            cv2.addWeighted(strobe, 0.55, canvas, 0.45, 0.0, canvas)
        objs = (
            ", ".join(assessment.accidents[0].involved_objects)
            if assessment.accidents
            else "collision"
        )
        fault_info = f" | FAULTY: {faulty_tag.upper()}" if faulty_tag else ""
        banner_txt = f"[!] ACCIDENT ALERT: {objs.upper()}{fault_info}"
        _draw_label_pill(
            canvas,
            banner_txt,
            max(12, w // 2 - min(w // 3, len(banner_txt) * 5)),
            max(78, h - 52),
            bg_color=COLOR_ACCIDENT,
            text_color=(255, 255, 255),
            font_scale=0.56 * ui_scale,
            thickness=2,
        )
    elif assessment.status == "NEAR_MISS":
        cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), COLOR_NEAR_MISS, 4)
        if assessment.near_misses:
            nm0 = assessment.near_misses[0]
            objs = ", ".join(nm0.involved_objects)
            ttc_part = f"TTC {nm0.min_ttc_sec:.2f}s" if nm0.min_ttc_sec is not None else "RISK"
            banner_txt = f"! CLOSE TO COLLISION: {objs.upper()} ({ttc_part}) !"
        else:
            banner_txt = "! NEAR-MISS RISK DETECTED !"
        _draw_label_pill(
            canvas,
            banner_txt,
            max(12, w // 2 - min(w // 3, len(banner_txt) * 5)),
            max(78, h - 52),
            bg_color=COLOR_NEAR_MISS,
            text_color=(15, 18, 25),
            font_scale=0.52 * ui_scale,
            thickness=2,
        )

    # 5. Semi-transparent dark top HUD bar
    bar_h = max(40, int(round(44 * ui_scale)))
    hud_overlay = canvas.copy()
    cv2.rectangle(hud_overlay, (0, 0), (w, bar_h), COLOR_DARK_BG, -1)
    cv2.addWeighted(hud_overlay, 0.78, canvas, 0.22, 0.0, canvas)
    cv2.line(canvas, (0, bar_h), (w, bar_h), (55, 70, 95), 1)

    if assessment.status == "ACCIDENT":
        status_label = "ACCIDENT DETECTED"
        status_col = COLOR_ACCIDENT
        status_txt_col = (255, 255, 255)
    elif assessment.status == "NEAR_MISS":
        status_label = "NEAR-MISS RISK"
        status_col = COLOR_NEAR_MISS
        status_txt_col = (15, 18, 25)
    else:
        status_label = "SAFE"
        status_col = COLOR_SAFE_BADGE
        status_txt_col = (15, 18, 25)

    font = cv2.FONT_HERSHEY_SIMPLEX
    badge_font_scale = 0.50 * ui_scale
    (stw, sth), _ = cv2.getTextSize(f"STATUS: {status_label}", font, badge_font_scale, 2)
    pill_x1, pill_y1 = 10, 6
    pill_x2 = pill_x1 + stw + 18
    pill_y2 = bar_h - 6
    cv2.rectangle(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), status_col, -1)
    cv2.putText(
        canvas,
        f"STATUS: {status_label}",
        (pill_x1 + 9, (pill_y1 + pill_y2 + sth) // 2 - 1),
        font,
        badge_font_scale,
        status_txt_col,
        2,
        cv2.LINE_AA,
    )

    mins = int(assessment.timestamp_sec // 60)
    secs = assessment.timestamp_sec % 60.0
    time_str = f"{mins:02d}:{secs:04.1f}"
    max_spd = float(getattr(assessment, "max_scene_speed_kmh", 0.0) or 0.0)
    telemetry = (
        f"Time: {time_str}  |  FPS: {fps_display:.1f}  |  "
        f"Max: {max_spd:.0f} km/h  |  "
        f"VRUs: {assessment.vru_count}  |  Vehicles: {assessment.vehicle_count}  |  "
        f"Risk: {assessment.risk_score}/100"
    )
    tel_scale = 0.46 * ui_scale
    (ttw, tth), _ = cv2.getTextSize(telemetry, font, tel_scale, 1)
    # Auto-shrink slightly if narrow frame (e.g. 640px)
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
