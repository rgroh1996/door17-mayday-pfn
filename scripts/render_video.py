"""Render the Steady-Cam Story Edition 1080p / 60 FPS MAYDAY-PFN Showcase Video & GIF.

Reads `outputs/mission_rollout.npz` offline (0 API calls!) and produces:
  - `outputs/mayday_pfn_showcase.mp4` (1920x1080 @ 60 FPS H.264 master)
  - `outputs/mayday_pfn_preview.gif`  (640x360 @ 15 FPS GitHub README hero GIF)
  - `outputs/keyframes/act{1..4}_*.png` (1920x1080 story stills)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image

from mayday_pfn.env.canyon_xml import build_canyon_xml
from mayday_pfn.viz.director import build_director_timeline
from mayday_pfn.viz.hud_compositor import HUDFrameData, composite_hud_1080p, project_3d_to_screen
from mayday_pfn.viz.scene_overlays import (
    SnowParticleField,
    compute_storm_severity,
    inject_flight_trails,
    inject_rotor_plumes_and_strike_fx,
)


def _interpolate_qpos(q0: np.ndarray, q1: np.ndarray, alpha: float, quat_slices: list[slice]) -> np.ndarray:
    q = (1.0 - alpha) * q0 + alpha * q1
    for sl in quat_slices:
        qn = np.linalg.norm(q[sl])
        if qn > 1e-8:
            q[sl] = q[sl] / qn
    return q


def render_showcase_video(
    rollout_path: Path = Path("outputs/mission_rollout.npz"),
    output_dir: Path = Path("outputs"),
    fps: int = 60,
    max_frames: int | None = None,
) -> dict[str, Path]:
    if not rollout_path.exists():
        raise FileNotFoundError(f"Rollout file not found: {rollout_path}. Run scripts/run_mission.py first.")

    tr = np.load(rollout_path, allow_pickle=True)
    phys_times = tr["phys_times"]
    phys_qpos = tr["phys_qpos"]
    phys_ctrl_cmd = tr["phys_ctrl_cmd"]
    phys_eff_thrust = tr["phys_eff_thrust"]
    phys_crashed = tr["phys_crashed"]
    phys_delivered = tr["phys_delivered"]

    ctrl_times = tr["ctrl_times"]
    ctrl_phases = tr["ctrl_phases"]
    ctrl_u0_est = tr["ctrl_u0_est"]
    ctrl_nan_active = tr["ctrl_nan_active"]
    ctrl_strike_active = tr["ctrl_strike_active"]
    seed_phase = float(tr["seed_phase"][0])

    xml = build_canyon_xml(("tabpfn", "pid", "mlp"), timestep=0.005)
    model = mujoco.MjModel.from_xml_string(xml)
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

    directives = build_director_timeline(
        t_sim_max=float(phys_times[-1]),
        phys_times=phys_times,
        hero_positions=all_positions["tabpfn"],
        fps=fps,
    )
    if max_frames is not None:
        directives = directives[:max_frames]

    output_dir.mkdir(parents=True, exist_ok=True)
    keyframe_dir = output_dir / "keyframes"
    keyframe_dir.mkdir(parents=True, exist_ok=True)

    mp4_path = output_dir / "mayday_pfn_showcase.mp4"
    gif_path = output_dir / "mayday_pfn_preview.gif"

    main_renderer = mujoco.Renderer(model, height=1080, width=1920)
    snow = SnowParticleField(n_particles=620, seed=17)

    writer = imageio.get_writer(
        mp4_path,
        fps=fps,
        codec="libx264",
        quality=None,
        pixelformat="yuv420p",
        macro_block_size=1,
        ffmpeg_params=["-crf", "23", "-preset", "medium"],
    )
    gif_frames: list[np.ndarray] = []

    saved_keyframes: set[str] = set()

    print(f"Rendering {len(directives)} story cinema frames ({len(directives) / fps:.1f}s @ {fps} FPS, 1920x1080)...")
    t0 = time.perf_counter()

    try:
        for d in directives:
            t_s = d.sim_time_s
            p_idx = int(np.clip(np.searchsorted(phys_times, t_s), 1, len(phys_times) - 1))
            t_prev, t_next = float(phys_times[p_idx - 1]), float(phys_times[p_idx])
            alpha = float(np.clip((t_s - t_prev) / max(t_next - t_prev, 1e-8), 0.0, 1.0))

            data.time = t_s
            data.qpos[:] = _interpolate_qpos(phys_qpos[p_idx - 1], phys_qpos[p_idx], alpha, quat_slices)
            mujoco.mj_forward(model, data)

            c_idx = int(np.clip(np.searchsorted(ctrl_times, t_s, side="right") - 1, 0, len(ctrl_times) - 1))
            phase = str(ctrl_phases[c_idx])
            adapted = phase == "ADAPTED_RECOVERY"
            severity = compute_storm_severity(t_s, chapter=d.chapter)

            # Dynamically thicken MuJoCo atmospheric blizzard fog & icy haze as the snowstorm escalates!
            model.vis.map.fogstart = float(5.5 - 2.3 * severity)
            model.vis.map.fogend = float(25.0 - 11.2 * severity)
            model.vis.rgba.haze[:] = [
                0.07 + 0.16 * severity,
                0.13 + 0.22 * severity,
                0.24 + 0.26 * severity,
                1.0,
            ]

            main_renderer.update_scene(data, camera=d.camera)
            # Continuous wind-driven 3D blizzard motion (using video_time_s during pauses so snow keeps swirling!)
            snow_clock = (t_s + 0.45 * d.video_time_s) if d.playback_speed > 0.01 else (t_s + 0.55 * d.video_time_s)
            hero_x = float(data.site_xpos[imu_site_ids["tabpfn"]][0])
            snow.inject(main_renderer.scene, snow_clock, seed_phase=seed_phase, severity=severity, focus_x=hero_x)

            active_trails = {}
            for d_i, n in enumerate(drone_names):
                crashed_before = np.where(phys_crashed[: p_idx + 1, d_i])[0]
                end_i = int(crashed_before[0]) if len(crashed_before) > 0 else p_idx
                active_trails[n] = all_positions[n][: end_i + 1]
            visible_crashes = {
                "mlp": crash_points["mlp"] if phys_crashed[p_idx, 2] else None,
                "pid": crash_points["pid"] if phys_crashed[p_idx, 1] else None,
            }
            inject_flight_trails(main_renderer.scene, active_trails, visible_crashes)

            inject_rotor_plumes_and_strike_fx(
                main_renderer.scene,
                model,
                data,
                t=t_s,
                cmd_tabpfn=phys_ctrl_cmd[p_idx, 0],
                eff_tabpfn=phys_eff_thrust[p_idx, 0],
                strike_active=bool(ctrl_strike_active[c_idx]),
                adapted=adapted,
            )

            # Project 3D drone positions (or crash sites) to 2D screen pixels for floating tags!
            gl_cam = main_renderer.scene.camera[0]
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
                screen_pts[n] = project_3d_to_screen(world_pt, cam_pos, cam_fwd, cam_up, f_near, f_top)

            main_rgb = main_renderer.render()

            hud_data = HUDFrameData(
                video_time_s=d.video_time_s,
                sim_time_s=t_s,
                playback_speed=d.playback_speed,
                storm_severity=severity,
                chapter=d.chapter,
                story_headline=d.story_headline,
                story_caption=d.story_caption,
                phase=phase,
                crashed_flags=phys_crashed[p_idx],
                delivered_flags=phys_delivered[p_idx],
                cmd_tabpfn=phys_ctrl_cmd[p_idx, 0],
                eff_tabpfn=phys_eff_thrust[p_idx, 0],
                u0_est=ctrl_u0_est[c_idx],
                nan_active=bool(ctrl_nan_active[c_idx]),
                strike_active=bool(ctrl_strike_active[c_idx]),
                drone_screen_pts=screen_pts,
            )
            frame_1080p = composite_hud_1080p(main_rgb, hud_data)
            writer.append_data(frame_1080p)

            if d.frame_idx % 4 == 0:
                small = np.array(Image.fromarray(frame_1080p).resize((640, 360), Image.Resampling.BILINEAR))
                gif_frames.append(small)

            # Save 4 clean story keyframes across escalating blizzard stages (from light snowfall -> peak whiteout -> tree!)
            if "act1_launch.png" not in saved_keyframes and d.chapter == "INTRO" and d.frame_idx >= 30:
                Image.fromarray(frame_1080p).save(keyframe_dir / "act1_launch.png")
                saved_keyframes.add("act1_launch.png")
            if "act2_bimodal_split.png" not in saved_keyframes and t_s >= 3.72:
                Image.fromarray(frame_1080p).save(keyframe_dir / "act2_bimodal_split.png")
                saved_keyframes.add("act2_bimodal_split.png")
            if "act3_mayday_strike.png" not in saved_keyframes and t_s >= 7.15:
                Image.fromarray(frame_1080p).save(keyframe_dir / "act3_mayday_strike.png")
                saved_keyframes.add("act3_mayday_strike.png")
            if "act4_nan_delivery.png" not in saved_keyframes and d.chapter == "VICTORY" and d.frame_idx >= len(directives) - 60:
                Image.fromarray(frame_1080p).save(keyframe_dir / "act4_nan_delivery.png")
                saved_keyframes.add("act4_nan_delivery.png")

            if (d.frame_idx + 1) % 250 == 0 or d.frame_idx == len(directives) - 1:
                elapsed = time.perf_counter() - t0
                print(f"  Rendered {d.frame_idx + 1}/{len(directives)} frames ({(d.frame_idx + 1) / elapsed:.1f} fps)")
    finally:
        writer.close()
        main_renderer.close()

    if gif_frames:
        pil_frames = [
            Image.fromarray(f).quantize(colors=128, method=Image.Quantize.FASTOCTREE) for f in gif_frames
        ]
        pil_frames[0].save(
            gif_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=int(round(1000.0 / (fps / 4.0))),
            loop=0,
            optimize=True,
        )

    print(f"Saved master video -> {mp4_path}")
    print(f"Saved preview GIF  -> {gif_path}")
    return {"mp4": mp4_path, "gif": gif_path, "keyframes": keyframe_dir}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render 1080p/60fps MAYDAY-PFN story showcase video")
    parser.add_argument("--rollout", type=Path, default=Path("outputs/mission_rollout.npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()
    render_showcase_video(
        rollout_path=args.rollout,
        output_dir=args.output_dir,
        fps=args.fps,
        max_frames=args.max_frames,
    )
