"""Clean Story Overlay + Escalating Foreground Blizzard & Lens-Frost VFX (1920x1080).

Combines:
  - Screen-space foreground blizzard wind streaks, soft out-of-focus snow bokeh, and corner ice-frost
    vignette that visibly intensify as `storm_severity` climbs from Light Snow -> Severe Gale -> Whiteout!
  - Floating 3D-projected Name Tags right above each drone (`TabPFN-4`, `Classical PID`, `Neural MLP`)
  - Compact top-left 3-Drone Race Scoreboard + Live Storm Severity Meter
  - Event-only top-right 4-Motor Power mini-card when Rotor #3 is struck by ice
  - Spacious, high-contrast movie-story bottom captions.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@lru_cache(maxsize=16)
def _get_font(size: int, mono: bool = False, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if mono:
        candidates = [
            "/System/Library/Fonts/SFNSMono.ttf",
            "/System/Library/Fonts/Menlo.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
    elif bold:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
    else:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    for p in candidates:
        try:
            return ImageFont.truetype(p, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


# Deterministic foreground snow bokeh & wind-slash particles in screen space
_FG_RNG = np.random.default_rng(2026)
_FG_N = 190
_FG_BASE_X = _FG_RNG.uniform(0.0, 1920.0, size=_FG_N)
_FG_BASE_Y = _FG_RNG.uniform(0.0, 1080.0, size=_FG_N)
_FG_SPEED = _FG_RNG.uniform(0.65, 1.55, size=_FG_N)
_FG_RADIUS = _FG_RNG.uniform(2.0, 6.2, size=_FG_N)
_FG_IS_STREAK = _FG_RNG.random(_FG_N) < 0.65


def _draw_foreground_blizzard_vfx(draw: ImageDraw.ImageDraw, video_t: float, severity: float, is_victory: bool) -> None:
    """Render escalating camera-lens snow bokeh, diagonal gale streaks, and icy corner frost."""
    # 1. Icy blue-white atmospheric frost creeping in from top/side edges during heavy storm
    if severity > 0.50 and not is_victory:
        frost = float(np.clip((severity - 0.50) / 0.50, 0.0, 1.0))
        # Subtle multi-band icy border glow
        for band, thick in enumerate((26, 14, 6)):
            a = int(round(frost * (24 + band * 26)))
            draw.rectangle((0, 0, 1920, 1080), outline=(175, 225, 255, a), width=thick)

    # 2. Foreground parallax snow bokeh & whipping diagonal blizzard streaks
    n_vis = int(round(_FG_N * (0.18 + 0.82 * severity)))
    # Horizontal wind whips faster and flatter across the screen as the storm worsens!
    vx_base = -(180.0 + 760.0 * (severity ** 1.4))
    vy_base = 140.0 + 340.0 * severity

    for i in range(n_vis):
        sp = float(_FG_SPEED[i])
        px = float((_FG_BASE_X[i] + vx_base * sp * video_t) % 1980.0) - 30.0
        py = float((_FG_BASE_Y[i] + vy_base * sp * video_t) % 1120.0) - 20.0
        rad = float(_FG_RADIUS[i]) * (0.75 + 0.45 * severity)

        # Keep central story subtitle box relatively clear of big bright foreground flakes
        in_caption_zone = (180 < px < 1740) and (py > 925)
        alpha_cap_scale = 0.30 if in_caption_zone else 1.0

        if _FG_IS_STREAK[i] and severity > 0.42:
            # Diagonal motion-blurred blizzard slash!
            dt_blur = 0.022 + 0.045 * severity
            x2 = px + vx_base * sp * dt_blur
            y2 = py + vy_base * sp * dt_blur
            a = int(round(np.clip((48 + 135 * severity) * alpha_cap_scale, 18, 195)))
            w = max(1, int(round(rad * 0.55)))
            draw.line((px, py, x2, y2), fill=(225, 242, 255, a), width=w)
        else:
            # Soft glowing foreground snow bokeh (outer halo + bright core)
            a_core = int(round(np.clip((65 + 130 * severity) * alpha_cap_scale, 20, 205)))
            a_halo = int(round(a_core * 0.36))
            r_h = rad * 1.65
            draw.ellipse((px - r_h, py - r_h, px + r_h, py + r_h), fill=(205, 234, 255, a_halo))
            draw.ellipse((px - rad, py - rad, px + rad, py + rad), fill=(242, 250, 255, a_core))


def project_3d_to_screen(
    pt_world: np.ndarray,
    cam_pos: np.ndarray,
    cam_fwd: np.ndarray,
    cam_up: np.ndarray,
    frustum_near: float,
    frustum_top: float,
    width: int = 1920,
    height: int = 1080,
) -> tuple[int, int] | None:
    """Project a 3D world point onto 2D pixel coordinates using MuJoCo's active GL camera frustum."""
    v = np.asarray(pt_world, dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64)
    zc = float(np.dot(v, cam_fwd))
    if zc <= 0.25:
        return None
    cam_right = np.cross(cam_fwd, cam_up)
    r_norm = np.linalg.norm(cam_right)
    if r_norm > 1e-8:
        cam_right = cam_right / r_norm

    tan_half_fovy = frustum_top / max(frustum_near, 1e-6)
    tan_half_fovx = tan_half_fovy * (float(width) / float(height))

    x_ndc = float(np.dot(v, cam_right)) / (zc * tan_half_fovx)
    y_ndc = float(np.dot(v, cam_up)) / (zc * tan_half_fovy)

    if abs(x_ndc) > 1.15 or abs(y_ndc) > 1.15:
        return None

    px = int(round((0.5 * x_ndc + 0.5) * width))
    py = int(round((0.5 - 0.5 * y_ndc) * height))
    return px, py


@dataclass
class HUDFrameData:
    video_time_s: float = 0.0
    sim_time_s: float = 0.0
    playback_speed: float = 0.34
    storm_severity: float = 0.40
    chapter: str = "RACE"
    story_headline: str = ""
    story_caption: str = ""
    phase: str = "NOMINAL"
    crashed_flags: np.ndarray = None          # (3,) [tabpfn, pid, mlp]
    delivered_flags: np.ndarray = None        # (3,)
    cmd_tabpfn: np.ndarray = None             # (4,)
    eff_tabpfn: np.ndarray = None             # (4,)
    u0_est: np.ndarray = None                 # (4,)
    nan_active: bool = False
    strike_active: bool = False
    drone_screen_pts: dict[str, tuple[int, int] | None] = None


def _draw_pill_tag(
    draw: ImageDraw.ImageDraw,
    center_xy: tuple[int, int],
    text: str,
    border_rgb: tuple[int, int, int],
    bg_rgba: tuple[int, int, int, int],
    text_rgb: tuple[int, int, int] = (255, 255, 255),
    font=None,
    pointer_to: tuple[int, int] | None = None,
) -> None:
    if font is None:
        font = _get_font(15, bold=True)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x, pad_y = 13, 7
    cx, cy = center_xy
    x0 = int(np.clip(cx - tw // 2 - pad_x, 16, 1904 - tw - 2 * pad_x))
    y0 = int(np.clip(cy - th // 2 - pad_y, 16, 915))
    x1 = x0 + tw + 2 * pad_x
    y1 = y0 + th + 2 * pad_y

    if pointer_to is not None:
        draw.line(((x0 + x1) // 2, y1, pointer_to[0], pointer_to[1]), fill=(*border_rgb, 190), width=2)

    draw.rounded_rectangle((x0, y0, x1, y1), radius=10, fill=bg_rgba, outline=(*border_rgb, 240), width=2)
    draw.text((x0 + pad_x, y0 + pad_y - 1), text, fill=(*text_rgb, 255), font=font)


def composite_hud_1080p(main_rgb: np.ndarray, hud: HUDFrameData) -> np.ndarray:
    """Composite foreground blizzard VFX, floating 3D drone tags, and spacious story captions."""
    base = Image.fromarray(main_rgb, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (1920, 1080), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    f_h1 = _get_font(28, bold=True)
    f_victory = _get_font(38, bold=True)
    f_sub = _get_font(21, bold=False)
    f_tag = _get_font(15, bold=True)
    f_card_t = _get_font(15, bold=True)
    f_mono = _get_font(13, mono=True)
    f_mono_b = _get_font(14, mono=True, bold=True)

    is_victory = hud.chapter == "VICTORY"
    is_intro = hud.chapter == "INTRO"

    # ── 1. Escalating Foreground Blizzard Snow & Lens Frost VFX (drawn behind UI labels so text stays crisp!) ──
    _draw_foreground_blizzard_vfx(draw, hud.video_time_s, hud.storm_severity, is_victory=is_victory)

    # Subtle red impact flash right at Rotor #3 ice strike (t = 3.50..3.82s)
    if hud.strike_active and 3.50 <= hud.sim_time_s <= 3.82:
        pulse = float(np.clip(1.0 - (hud.sim_time_s - 3.50) / 0.32, 0.0, 1.0))
        draw.rectangle((0, 0, 1920, 1080), outline=(255, 45, 70, int(round(145 * pulse))), width=10)

    # ── 2. Floating 3D-Projected Drone Name Tags ──
    pts = hud.drone_screen_pts or {}
    mlp_pt = pts.get("mlp")
    if mlp_pt is not None:
        if hud.crashed_flags[2]:
            _draw_pill_tag(
                draw,
                (mlp_pt[0] - 48, mlp_pt[1] - 42),
                "X Neural MLP · CRASHED!",
                border_rgb=(255, 68, 92),
                bg_rgba=(95, 14, 28, 220),
                font=f_tag,
                pointer_to=mlp_pt,
            )
        else:
            _draw_pill_tag(
                draw,
                (mlp_pt[0] - 85, mlp_pt[1] + 34),
                "Neural MLP",
                border_rgb=(255, 82, 112),
                bg_rgba=(25, 12, 24, 198),
                font=f_tag,
                pointer_to=mlp_pt,
            )

    pid_pt = pts.get("pid")
    if pid_pt is not None:
        if hud.crashed_flags[1]:
            _draw_pill_tag(
                draw,
                (pid_pt[0] + 55, pid_pt[1] - 42),
                "X Classical PID · CRASHED!",
                border_rgb=(255, 155, 38),
                bg_rgba=(92, 42, 10, 220),
                font=f_tag,
                pointer_to=pid_pt,
            )
        else:
            _draw_pill_tag(
                draw,
                (pid_pt[0] - 95, pid_pt[1] - 44),
                "Classical PID",
                border_rgb=(255, 172, 42),
                bg_rgba=(28, 20, 10, 198),
                font=f_tag,
                pointer_to=pid_pt,
            )

    hero_pt = pts.get("tabpfn")
    if hero_pt is not None:
        if is_victory or hud.delivered_flags[0]:
            hero_txt = "● TabPFN-4 · GIFT DELIVERED!"
            h_border, h_bg = (52, 250, 158), (10, 72, 46, 236)
        elif hud.phase == "MAYDAY_PROBING":
            hero_txt = "● TabPFN-4 · ADAPTING IN-CONTEXT..."
            h_border, h_bg = (255, 195, 45), (78, 45, 8, 234)
        elif hud.nan_active:
            hero_txt = "● TabPFN-4 · FLYING WITH 5 NaN SENSORS"
            h_border, h_bg = (55, 235, 255), (10, 42, 68, 230)
        elif hud.phase == "ADAPTED_RECOVERY":
            hero_txt = "● TabPFN-4 · COMPENSATED (2.4x R3 THROTTLE)"
            h_border, h_bg = (52, 245, 175), (10, 58, 46, 230)
        else:
            hero_txt = "● TabPFN-4 (Zero Training)"
            h_border, h_bg = (45, 232, 255), (8, 32, 56, 226)

        _draw_pill_tag(
            draw,
            (hero_pt[0] + 65, hero_pt[1] - 58),
            hero_txt,
            border_rgb=h_border,
            bg_rgba=h_bg,
            font=f_tag,
            pointer_to=hero_pt,
        )

    # ── 3. Top-Left Minimal 3-Drone Race Scoreboard + Blizzard Gauge ──
    draw.rounded_rectangle((28, 24, 404, 172), radius=14, fill=(8, 16, 30, 208), outline=(58, 122, 180, 170), width=1)
    rows = [
        ("TabPFN-4 (Ours)", (38, 235, 255), bool(hud.crashed_flags[0]), is_victory or bool(hud.delivered_flags[0])),
        ("Classical PID", (255, 168, 38), bool(hud.crashed_flags[1]), False),
        ("Neural MLP", (255, 72, 102), bool(hud.crashed_flags[2]), False),
    ]
    for i, (name, dot_rgb, crashed, won) in enumerate(rows):
        ry = 36 + i * 29
        c_dot = (55, 250, 155, 255) if won else ((120, 128, 140, 200) if crashed else (*dot_rgb, 255))
        draw.ellipse((44, ry + 3, 56, ry + 15), fill=c_dot)
        status = "WINNER" if won else ("CRASHED" if crashed else "ALIVE")
        s_col = (72, 255, 168, 255) if won else ((255, 105, 118, 235) if crashed else (225, 238, 252, 240))
        draw.text((68, ry), name, fill=(242, 248, 255, 245) if not crashed else (155, 168, 185, 210), font=f_mono_b)
        draw.text((284, ry), status, fill=s_col, font=f_mono_b)

    # Compact visual Storm Severity bar at bottom of top-left card so viewer sees the blizzard escalating!
    sev = hud.storm_severity
    if is_victory:
        storm_lbl, s_bar_c = "CLEARING", (72, 235, 175, 230)
    elif sev >= 0.88:
        storm_lbl, s_bar_c = "WHITEOUT!", (255, 110, 68, 240)
    elif sev >= 0.65:
        storm_lbl, s_bar_c = "ICE GALE", (115, 215, 255, 240)
    else:
        storm_lbl, s_bar_c = "SNOWFALL", (95, 188, 240, 220)
    draw.text((44, 134), "STORM:", fill=(168, 198, 228, 230), font=f_mono_b)
    draw.rounded_rectangle((108, 136, 272, 152), radius=5, fill=(22, 38, 62, 230))
    sw_px = int(round(np.clip(sev, 0.1, 1.0) * (272 - 108)))
    draw.rounded_rectangle((108, 136, 108 + sw_px, 152), radius=5, fill=s_bar_c)
    draw.text((284, 134), storm_lbl, fill=s_bar_c, font=f_mono_b)

    if 0.05 < hud.playback_speed <= 0.20:
        draw.rounded_rectangle((420, 28, 606, 62), radius=10, fill=(215, 36, 62, 232))
        draw.text((434, 36), "● SLOW-MOTION", fill=(255, 255, 255, 255), font=f_mono_b)

    # ── 4. Top-Right Context-Only Mini-Card (ONLY appears when Rotor #3 breaks!) ──
    if hud.strike_active:
        cx0, cy0, cx1, cy1 = 1524, 24, 1892, 198
        adapted = hud.phase == "ADAPTED_RECOVERY"
        c_border = (52, 245, 168, 225) if adapted else (255, 78, 96, 235)
        draw.rounded_rectangle((cx0, cy0, cx1, cy1), radius=14, fill=(8, 16, 30, 216), outline=c_border, width=2)

        hdr = "TABPFN-4 COMPENSATED THROTTLE" if adapted else "ROTOR #3 ICED (-58% LIFT)"
        hdr_c = (72, 255, 175, 255) if adapted else (255, 102, 115, 255)
        draw.text((cx0 + 18, cy0 + 13), hdr, fill=hdr_c, font=f_card_t)

        for r_i in range(4):
            by = cy0 + 44 + r_i * 28
            lbl = "Motor 3 *" if r_i == 2 else f"Motor {r_i + 1}  "
            draw.text((cx0 + 18, by + 2), lbl, fill=(255, 255, 255, 255) if r_i == 2 else (188, 208, 230, 225), font=f_mono_b if r_i == 2 else f_mono)

            bx0, bx1 = cx0 + 112, cx1 - 68
            draw.rounded_rectangle((bx0, by + 2, bx1, by + 20), radius=5, fill=(24, 38, 60, 230))
            cmd_w = int(round(np.clip(hud.cmd_tabpfn[r_i] / 13.0, 0.0, 1.0) * (bx1 - bx0)))
            if cmd_w > 2:
                b_col = ((48, 242, 162, 235) if adapted else (255, 65, 88, 235)) if r_i == 2 else (38, 198, 245, 215)
                draw.rounded_rectangle((bx0, by + 2, bx0 + cmd_w, by + 20), radius=5, fill=b_col)
            mult = hud.u0_est[r_i] / 4.0
            tag_r = f"{mult:.1f}x!" if (r_i == 2 and adapted) else f"{hud.cmd_tabpfn[r_i]:4.1f}N"
            draw.text((bx1 + 8, by + 2), tag_r, fill=(72, 255, 175, 255) if (r_i == 2 and adapted) else (205, 222, 242, 230), font=f_mono_b if r_i == 2 else f_mono)

        if hud.nan_active:
            draw.rounded_rectangle((cx0, cy1 + 10, cx1, cy1 + 46), radius=10, fill=(175, 72, 18, 230), outline=(255, 162, 65, 230), width=1)
            draw.text((cx0 + 16, cy1 + 19), "● 5 Frozen NaN Sensors Handled Live", fill=(255, 255, 255, 255), font=f_mono_b)

    # ── 5. Bottom Movie-Story Banner (high contrast, generous reading time!) ──
    bx0, bx1 = 150, 1770
    by0, by1 = (916, 1052) if is_victory else (940, 1052)
    b_outline = (62, 250, 165, 235) if is_victory else ((85, 225, 255, 205) if is_intro else (68, 138, 198, 180))
    b_fill = (8, 34, 26, 232) if is_victory else (8, 15, 28, 224)

    draw.rounded_rectangle((bx0, by0, bx1, by1), radius=16, fill=b_fill, outline=b_outline, width=2 if (is_victory or is_intro) else 1)

    h_font = f_victory if is_victory else f_h1
    hb = draw.textbbox((0, 0), hud.story_headline, font=h_font)
    hw = hb[2] - hb[0]
    h_col = (78, 255, 172, 255) if is_victory else (88, 235, 255, 255)
    draw.text((960 - hw // 2, by0 + (16 if is_victory else 14)), hud.story_headline, fill=h_col, font=h_font)

    sb = draw.textbbox((0, 0), hud.story_caption, font=f_sub)
    sw = sb[2] - sb[0]
    draw.text((960 - sw // 2, by0 + (68 if is_victory else 58)), hud.story_caption, fill=(240, 247, 255, 252), font=f_sub)

    out = Image.alpha_composite(base, overlay).convert("RGB")
    return np.array(out, dtype=np.uint8)
