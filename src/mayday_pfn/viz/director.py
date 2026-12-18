"""Relaxed, Reader-Friendly Steady-Cam Story Director for MAYDAY-PFN (~42 seconds @ 60 FPS).

Paced specifically so every story caption stays on screen for ~6–8 full seconds:
  - 3.6s calm Pre-Flight Intro Hold
  - 0.34x gentle cruise flight (plenty of time to read AND watch the 3 drones weave through the storm!)
  - 0.15x dramatic Slow-Motion during the Rotor #3 Ice Strike & self-healing adaptation
  - 0.26x through the Whiteout Blizzard NaN Blackout
  - 4.5s triumphant Christmas Tree Victory Hold.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass
class FrameDirective:
    """Per-video-frame camera, slow-mo speed, and story subtitle metadata."""

    frame_idx: int
    video_time_s: float
    sim_time_s: float
    playback_speed: float
    chapter: str            # "INTRO" | "RACE" | "MAYDAY" | "RECOVERY" | "BLIZZARD_NAN" | "VICTORY"
    story_headline: str
    story_caption: str
    camera: mujoco.MjvCamera


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = float(np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def playback_speed_at_sim_time(t_sim: float, t_end: float) -> float:
    """Reader-friendly pacing: ~0.34x cruise, dipping to 0.15x slow-mo at Rotor #3 strike & 0.25x in whiteout."""
    w_strike = _smoothstep(3.30, 3.48, t_sim) * (1.0 - _smoothstep(4.35, 4.78, t_sim))
    w_blizzard = _smoothstep(6.35, 6.75, t_sim)

    speed = 0.34
    speed = speed * (1.0 - w_strike) + 0.15 * w_strike
    speed = speed * (1.0 - w_blizzard) + 0.25 * w_blizzard
    return float(np.clip(speed, 0.14, 0.50))


def story_text_for_frame(chapter: str, t_sim: float) -> tuple[str, str]:
    """Five well-spaced story chapters (~6-8 seconds each!) so viewers never feel rushed."""
    if chapter == "INTRO":
        return (
            "ELF PINE'S CHRISTMAS CHALLENGE",
            "3 drones must fly a fragile Christmas gift through a worsening Arctic snowstorm to the Christmas tree.",
        )
    if chapter == "VICTORY":
        return (
            "TABPFN-4 SAVES CHRISTMAS!",
            "Sole survivor! Zero gradient training · Adapted in-context to -58% rotor loss (2.4x throttle) · Gift delivered!",
        )
    if t_sim < 3.45:
        return (
            "CHAPTER 1 · INTO THE RISING SNOWSTORM",
            "TabPFN-4 (zero training, pure sensor tables) races Classical PID and a trained Neural Network (MLP).",
        )
    if t_sim < 4.35:
        return (
            "CHAPTER 2 · BLIZZARD ICE CRIPPLES ROTOR #3 (-58% LIFT!)",
            "The storm worsens! Front-left motor loses 58% efficiency — watch how each controller reacts...",
        )
    if t_sim < 6.55:
        return (
            "CHAPTER 3 · ZERO-TRAINING IN-CONTEXT FAULT ADAPTATION",
            "Neural MLP & Classical PID crash! TabPFN-4 learns the damaged physics in 0.48s and boosts Motor 3 throttle 2.4x.",
        )
    return (
        "CHAPTER 4 · PEAK WHITEOUT — 5 SENSORS FREEZE TO NaN",
        "In peak blizzard gale, 5 sensors freeze out (NaN). TabPFN-4 handles missing data natively and reaches the tree!",
    )


def _make_steady_chase_camera(
    smoothed_focus: np.ndarray,
    t_sim: float,
    t_end: float,
    is_intro: bool,
    is_victory: bool,
) -> mujoco.MjvCamera:
    """Single steady behind-the-shoulder chase camera looking +X toward the Christmas tree (zero spinning!)."""
    w_strike_zoom = _smoothstep(3.30, 3.55, t_sim) * (1.0 - _smoothstep(4.65, 5.20, t_sim))
    w_end = _smoothstep(t_end - 1.8, t_end, t_sim)

    az = -15.0 - 5.0 * w_strike_zoom - 6.0 * w_end
    el = -17.5 + 2.5 * w_strike_zoom - 1.5 * w_end
    dist = 3.55 - 0.80 * w_strike_zoom + 0.15 * w_end
    if is_intro:
        dist = 3.25
        el = -16.0
    elif is_victory:
        dist = 3.85
        el = -15.5

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = smoothed_focus
    cam.distance = float(dist)
    cam.azimuth = float(az)
    cam.elevation = float(el)
    return cam


def build_director_timeline(
    t_sim_max: float,
    phys_times: np.ndarray,
    hero_positions: np.ndarray,
    fps: int = 60,
) -> list[FrameDirective]:
    """Generate ~43s @ 60 FPS story timeline with generous reading holds and zero camera rotations."""
    dt_vid = 1.0 / float(fps)
    directives: list[FrameDirective] = []
    frame_idx = 0
    t_vid = 0.0

    p0 = hero_positions[0].copy()
    cam_focus = np.array([p0[0] + 0.85, 0.30 * p0[1], 1.18], dtype=np.float64)

    # 1. Relaxed Pre-Flight Intro Story Hold (3.6 seconds = 216 frames)
    intro_frames = int(round(3.6 * fps))
    for _ in range(intro_frames):
        hl, cap = story_text_for_frame("INTRO", float(phys_times[0]))
        cam = _make_steady_chase_camera(cam_focus.copy(), float(phys_times[0]), t_sim_max, is_intro=True, is_victory=False)
        directives.append(
            FrameDirective(
                frame_idx=frame_idx,
                video_time_s=t_vid,
                sim_time_s=float(phys_times[0]),
                playback_speed=0.0,
                chapter="INTRO",
                story_headline=hl,
                story_caption=cap,
                camera=cam,
            )
        )
        frame_idx += 1
        t_vid += dt_vid

    # 2. Main Canyon Flight (~35 seconds of smooth, readable Steadicam flight)
    t_sim = float(phys_times[0])
    while t_sim <= t_sim_max and frame_idx < 5000:
        spd = playback_speed_at_sim_time(t_sim, t_sim_max)
        idx = int(np.clip(np.searchsorted(phys_times, t_sim), 0, len(phys_times) - 1))
        hp = hero_positions[idx]

        w_tree = _smoothstep(t_sim_max - 1.6, t_sim_max, t_sim)
        target_focus = np.array(
            [
                hp[0] + 0.85 * (1.0 - w_tree) + 0.65 * w_tree,
                0.30 * hp[1] * (1.0 - w_tree),
                (0.75 * hp[2] + 0.28) * (1.0 - w_tree) + 1.30 * w_tree,
            ],
            dtype=np.float64,
        )
        cam_focus = 0.93 * cam_focus + 0.07 * target_focus

        if t_sim < 3.45:
            chap = "RACE"
        elif t_sim < 4.35:
            chap = "MAYDAY"
        elif t_sim < 6.55:
            chap = "RECOVERY"
        else:
            chap = "BLIZZARD_NAN"

        hl, cap = story_text_for_frame(chap, t_sim)
        cam = _make_steady_chase_camera(cam_focus.copy(), t_sim, t_sim_max, is_intro=False, is_victory=False)

        directives.append(
            FrameDirective(
                frame_idx=frame_idx,
                video_time_s=t_vid,
                sim_time_s=t_sim,
                playback_speed=spd,
                chapter=chap,
                story_headline=hl,
                story_caption=cap,
                camera=cam,
            )
        )
        t_sim += dt_vid * spd
        t_vid += dt_vid
        frame_idx += 1

    # 3. Triumphant Christmas Tree Victory Hold (4.5 seconds = 270 frames)
    victory_frames = int(round(4.5 * fps))
    hp_end = hero_positions[-1]
    end_focus_target = np.array([hp_end[0] + 0.65, 0.0, 1.32], dtype=np.float64)
    for k in range(victory_frames):
        cam_focus = 0.94 * cam_focus + 0.06 * end_focus_target
        hl, cap = story_text_for_frame("VICTORY", t_sim_max)
        cam = _make_steady_chase_camera(cam_focus.copy(), t_sim_max, t_sim_max, is_intro=False, is_victory=True)
        cam.azimuth = float(cam.azimuth - 3.5 * (k / max(victory_frames, 1)))
        directives.append(
            FrameDirective(
                frame_idx=frame_idx,
                video_time_s=t_vid,
                sim_time_s=t_sim_max,
                playback_speed=0.0,
                chapter="VICTORY",
                story_headline=hl,
                story_caption=cap,
                camera=cam,
            )
        )
        frame_idx += 1
        t_vid += dt_vid

    return directives
