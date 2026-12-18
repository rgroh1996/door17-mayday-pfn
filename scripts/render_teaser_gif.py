"""Render a 7.5-second Full-Widescreen (`960x420`) 3D Cliffhanger Teaser GIF for the GitHub README.

No confusing side panels or split-screen diagrams — 100% unobstructed widescreen 3D snowstorm cinema
where your eyes stay locked on the drones:
  - 0.0s - 2.1s: 3 drones (`TabPFN-4`, `Classical PID`, `Neural MLP`) fly with swinging Christmas gifts
                 into the rising blizzard toward the glowing Christmas tree in the distance.
  - 2.1s - 4.8s: Slow-motion ice strike! Orange sparks erupt off Rotor #3 (`Rotor #3 Broken (-58%)`).
                 Rival controllers lose control and drop into the snow.
  - 4.8s - 7.5s: TabPFN-4's broken rotor lights up emerald green (`TabPFN-4 Self-Healed (0 training)`),
                 stabilizes its gift box, and powers into the snowstorm toward the glowing tree!
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mayday_pfn.env.canyon_xml import build_canyon_xml
from mayday_pfn.viz.hud_compositor import project_3d_to_screen
from mayday_pfn.viz.scene_overlays import (
    SnowParticleField,
    compute_storm_severity,
    inject_flight_trails,
    inject_rotor_plumes_and_strike_fx,
)


@lru_cache(maxsize=8)
def _font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    paths = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for p in paths:
        try:
            return ImageFont.truetype(p, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _interpolate_qpos(q0: np.ndarray, q1: np.ndarray, alpha: float, quat_slices: list[slice]) -> np.ndarray:
    q = (1.0 - alpha) * q0 + alpha * q1
    for sl in quat_slices:
        qn = np.linalg.norm(q[sl])
        if qn > 1e-8:
            q[sl] = q[sl] / qn
    return q


def _draw_tag(
    draw: ImageDraw.ImageDraw,
    center_xy: tuple[int, int],
    text: str,
    border_rgb: tuple[int, int, int],
    bg_rgba: tuple[int, int, int, int],
    font,
    W: int,
    H: int,
    pointer_to: tuple[int, int] | None = None,
) -> None:
    tb = draw.textbbox((0, 0), text, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    px, py = 12, 6
    x0 = int(np.clip(center_xy[0] - tw // 2 - px, 12, W - tw - 2 * px - 12))
    y0 = int(np.clip(center_xy[1] - th // 2 - py, 12, H - th - 2 * py - 12))
    x1, y1 = x0 + tw + 2 * px, y0 + th + 2 * py

    if pointer_to is not None:
        draw.line(((x0 + x1) // 2, y1, pointer_to[0], pointer_to[1]), fill=(*border_rgb, 195), width=2)

    draw.rounded_rectangle((x0, y0, x1, y1), radius=10, fill=bg_rgba, outline=(*border_rgb, 240), width=2)
    draw.text((x0 + px, y0 + py - 1), text, fill=(255, 255, 255, 255), font=font)


def _overlay_teaser_ui(
    rgb: np.ndarray,
    frame_i: int,
    t_sim: float,
    phase: str,
    crashed_flags: np.ndarray,
    screen_pts: dict[str, tuple[int, int] | None],
    severity: float,
) -> Image.Image:
    H, W = rgb.shape[:2]
    base = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Foreground whipping snow slashes across the full widescreen lens
    rng = np.random.default_rng(2026)
    bx = rng.uniform(0, W + 40, size=85)
    by = rng.uniform(0, H + 30, size=85)
    vid_t = frame_i / 17.0
    n_vis = int(round(85 * (0.35 + 0.65 * severity)))
    vx = -(260.0 + 480.0 * severity)
    vy = 135.0 + 210.0 * severity
    for i in range(n_vis):
        px = float((bx[i] + vx * vid_t * (0.7 + 0.5 * (i % 3))) % (W + 40)) - 20.0
        py = float((by[i] + vy * vid_t * (0.7 + 0.5 * (i % 3))) % (H + 30)) - 15.0
        if i % 3 != 0:
            draw.line((px, py, px + vx * 0.032, py + vy * 0.032), fill=(228, 244, 255, 145), width=2)
        else:
            draw.ellipse((px - 2.5, py - 2.5, px + 2.5, py + 2.5), fill=(240, 248, 255, 155))

    # Subtle red edge flash right when Rotor #3 shatters (t = 3.50..3.80s)
    if 3.50 <= t_sim <= 3.80:
        a = int(round(140 * (1.0 - (t_sim - 3.50) / 0.30)))
        draw.rectangle((0, 0, W, H), outline=(255, 52, 78, a), width=7)

    f_hero = _font(14, bold=True)
    f_comp = _font(13, bold=True)

    # Competitor floating tags (fade out cleanly a moment after crashing so the screen stays uncluttered)
    mlp_pt = screen_pts.get("mlp")
    if mlp_pt is not None and t_sim < 6.45:
        if crashed_flags[2]:
            _draw_tag(draw, (mlp_pt[0] - 40, mlp_pt[1] - 34), "X Neural MLP · Crashed", (255, 72, 96), (92, 14, 28, 215), f_comp, W, H, mlp_pt)
        else:
            _draw_tag(draw, (mlp_pt[0] + 72, mlp_pt[1] + 24), "Neural MLP", (255, 88, 114), (24, 12, 24, 185), f_comp, W, H, mlp_pt)

    pid_pt = screen_pts.get("pid")
    if pid_pt is not None and t_sim < 6.55:
        if crashed_flags[1]:
            _draw_tag(draw, (pid_pt[0] - 55, pid_pt[1] - 36), "X Classical PID · Crashed", (255, 158, 42), (92, 42, 10, 215), f_comp, W, H, pid_pt)
        else:
            _draw_tag(draw, (pid_pt[0] - 82, pid_pt[1] - 36), "Classical PID", (255, 172, 45), (28, 20, 10, 185), f_comp, W, H, pid_pt)

    # Hero TabPFN-4 floating tag tells the entire 3-beat teaser story right over the drone!
    hero_pt = screen_pts.get("tabpfn")
    if hero_pt is not None:
        if t_sim < 3.50:
            txt = "● TabPFN-4 (Zero Training)"
            bd, bg = (52, 232, 255), (8, 32, 56, 225)
        elif phase != "ADAPTED_RECOVERY":
            txt = "● Rotor #3 Iced (-58% Lift) -> Adapting In-Context..."
            bd, bg = (255, 92, 108), (118, 18, 36, 232)
        else:
            txt = "● TabPFN-4 · Compensated Damaged Rotor (2.4x Throttle!)"
            bd, bg = (55, 248, 168), (10, 68, 44, 235)
        _draw_tag(draw, (hero_pt[0] + 45, hero_pt[1] - 50), txt, bd, bg, f_hero, W, H, hero_pt)

    draw.rounded_rectangle((1, 1, W - 2, H - 2), radius=12, outline=(52, 108, 162, 185), width=2)
    return Image.alpha_composite(base, overlay).convert("RGB")


def render_teaser_gif(
    rollout_path: Path = Path("outputs/mission_rollout.npz"),
    output_path: Path = Path("outputs/mayday_pfn_teaser.gif"),
    fps: int = 14,
) -> Path:
    tr = np.load(rollout_path, allow_pickle=True)
    phys_times = tr["phys_times"]
    phys_qpos = tr["phys_qpos"]
    phys_ctrl_cmd = tr["phys_ctrl_cmd"]
    phys_eff_thrust = tr["phys_eff_thrust"]
    phys_crashed = tr["phys_crashed"]

    ctrl_times = tr["ctrl_times"]
    ctrl_phases = tr["ctrl_phases"]
    ctrl_strike_active = tr["ctrl_strike_active"]
    seed_phase = float(tr["seed_phase"][0])

    W, H = 800, 350
    xml = build_canyon_xml(("tabpfn", "pid", "mlp"), timestep=0.005)
    model = mujoco.MjModel.from_xml_string(xml)
    model.vis.global_.offwidth = W
    model.vis.global_.offheight = H
    data = mujoco.MjData(model)

    drone_names = ("tabpfn", "pid", "mlp")
    quat_slices: list[slice] = []
    imu_site_ids: dict[str, int] = {}
    for name in drone_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_root")
        qadr = int(model.jnt_qposadr[jid])
        quat_slices.append(slice(qadr + 3, qadr + 7))
        imu_site_ids[name] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{name}_imu")

    all_positions = {n: np.zeros((len(phys_times), 3), dtype=np.float64) for n in drone_names}
    crash_points: dict[str, np.ndarray | None] = {"tabpfn": None, "pid": None, "mlp": None}
    for i in range(len(phys_times)):
        data.qpos[:] = phys_qpos[i]
        mujoco.mj_kinematics(model, data)
        for d_idx, n in enumerate(drone_names):
            p = data.site_xpos[imu_site_ids[n]].copy()
            all_positions[n][i] = p
            if phys_crashed[i, d_idx] and crash_points[n] is None:
                crash_points[n] = p.copy()

    # 105 frames @ 14 FPS = 7.50 seconds relaxed widescreen cliffhanger (< 9 MB for instant GitHub README autoplay!)
    t_seg1 = np.linspace(2.45, 3.48, 30, endpoint=False)
    t_seg2 = np.linspace(3.48, 4.18, 38, endpoint=False)
    t_seg3 = np.linspace(4.18, 7.15, 37, endpoint=True)
    sim_schedule = np.concatenate([t_seg1, t_seg2, t_seg3])

    renderer = mujoco.Renderer(model, height=H, width=W)
    snow = SnowParticleField(n_particles=560, seed=17)

    p_init = all_positions["tabpfn"][int(np.searchsorted(phys_times, sim_schedule[0]))]
    cam_focus = np.array([p_init[0] + 0.65, 0.32 * p_init[1], p_init[2] - 0.04], dtype=np.float64)

    frames_rgb: list[Image.Image] = []
    kf_dir = output_path.parent / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)

    try:
        for f_i, t_s in enumerate(sim_schedule):
            p_idx = int(np.clip(np.searchsorted(phys_times, t_s), 1, len(phys_times) - 1))
            t_prev, t_next = float(phys_times[p_idx - 1]), float(phys_times[p_idx])
            alpha = float(np.clip((t_s - t_prev) / max(t_next - t_prev, 1e-8), 0.0, 1.0))

            data.time = float(t_s)
            data.qpos[:] = _interpolate_qpos(phys_qpos[p_idx - 1], phys_qpos[p_idx], alpha, quat_slices)
            mujoco.mj_forward(model, data)

            c_idx = int(np.clip(np.searchsorted(ctrl_times, t_s, side="right") - 1, 0, len(ctrl_times) - 1))
            phase = str(ctrl_phases[c_idx])
            adapted = phase == "ADAPTED_RECOVERY"
            severity = compute_storm_severity(float(t_s))

            model.vis.map.fogstart = float(5.2 - 2.0 * severity)
            model.vis.map.fogend = float(24.0 - 9.5 * severity)
            model.vis.rgba.haze[:] = [0.08 + 0.14 * severity, 0.15 + 0.20 * severity, 0.26 + 0.24 * severity, 1.0]

            hp = data.site_xpos[imu_site_ids["tabpfn"]].copy()
            target_focus = np.array([hp[0] + 0.65, 0.32 * hp[1], 0.80 * hp[2] + 0.20], dtype=np.float64)
            cam_focus = 0.88 * cam_focus + 0.12 * target_focus

            # Steady forward chase camera (zero spinning!) with subtle dolly-in on the sparks
            in_strike = float(np.exp(-0.5 * ((t_s - 3.85) / 0.55) ** 2))
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = cam_focus
            cam.distance = float(3.05 - 0.55 * in_strike)
            cam.azimuth = -17.0
            cam.elevation = -16.0

            renderer.update_scene(data, camera=cam)
            snow.inject(renderer.scene, float(t_s) + 0.35 * (f_i / fps), seed_phase=seed_phase, severity=severity, focus_x=float(hp[0]))

            active_trails = {}
            for d_i, n in enumerate(drone_names):
                crashed_before = np.where(phys_crashed[: p_idx + 1, d_i])[0]
                end_i = int(crashed_before[0]) if len(crashed_before) > 0 else p_idx
                active_trails[n] = all_positions[n][: end_i + 1]
            visible_crashes = {
                "mlp": crash_points["mlp"] if phys_crashed[p_idx, 2] else None,
                "pid": crash_points["pid"] if phys_crashed[p_idx, 1] else None,
            }
            inject_flight_trails(renderer.scene, active_trails, visible_crashes)

            inject_rotor_plumes_and_strike_fx(
                renderer.scene,
                model,
                data,
                t=float(t_s),
                cmd_tabpfn=phys_ctrl_cmd[p_idx, 0],
                eff_tabpfn=phys_eff_thrust[p_idx, 0],
                strike_active=bool(ctrl_strike_active[c_idx]),
                adapted=adapted,
            )

            gl_cam = renderer.scene.camera[0]
            cam_pos = np.array(gl_cam.pos, dtype=np.float64)
            cam_fwd = np.array(gl_cam.forward, dtype=np.float64)
            cam_up = np.array(gl_cam.up, dtype=np.float64)
            f_near = float(gl_cam.frustum_near)
            f_top = float(gl_cam.frustum_top)

            screen_pts: dict[str, tuple[int, int] | None] = {}
            for d_i, n in enumerate(drone_names):
                if phys_crashed[p_idx, d_i] and crash_points[n] is not None:
                    world_pt = crash_points[n] + np.array([0.0, 0.0, 0.14])
                else:
                    world_pt = data.site_xpos[imu_site_ids[n]].copy() + np.array([0.0, 0.0, 0.12])
                screen_pts[n] = project_3d_to_screen(world_pt, cam_pos, cam_fwd, cam_up, f_near, f_top, width=W, height=H)

            raw_rgb = renderer.render()
            composed = _overlay_teaser_ui(
                rgb=raw_rgb,
                frame_i=f_i,
                t_sim=float(t_s),
                phase=phase,
                crashed_flags=phys_crashed[p_idx],
                screen_pts=screen_pts,
                severity=severity,
            )
            frames_rgb.append(composed)

            if f_i == 12:
                composed.save(kf_dir / "teaser_1_race.png")
            if f_i == 48:
                composed.save(kf_dir / "teaser_strike_still.png")
            if f_i == 98:
                composed.save(kf_dir / "teaser_hero_still.png")
    finally:
        renderer.close()

    combo = Image.new("RGB", (W, H * 2))
    combo.paste(frames_rgb[40], (0, 0))
    combo.paste(frames_rgb[80], (0, H))
    pal_ref = combo.quantize(colors=160, method=Image.Quantize.FASTOCTREE)
    q_frames = [f.quantize(palette=pal_ref, dither=Image.Dither.NONE) for f in frames_rgb]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    q_frames[0].save(
        output_path,
        save_all=True,
        append_images=q_frames[1:],
        duration=int(round(1000.0 / fps)),
        loop=0,
        optimize=True,
    )
    mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Saved full-widescreen 7.5s README teaser GIF -> {output_path} ({len(q_frames)} frames, {mb:.2f} MB)")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render 7.5s Full-Widescreen 3D Cliffhanger README Teaser GIF")
    parser.add_argument("--rollout", type=Path, default=Path("outputs/mission_rollout.npz"))
    parser.add_argument("--output", type=Path, default=Path("outputs/mayday_pfn_teaser.gif"))
    args = parser.parse_args()
    render_teaser_gif(rollout_path=args.rollout, output_path=args.output)
