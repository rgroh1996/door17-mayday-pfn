"""Visualization, multi-camera choreography, and 1080p HUD compositing package."""

from mayday_pfn.viz.director import FrameDirective, build_director_timeline
from mayday_pfn.viz.hud_compositor import HUDFrameData, composite_hud_1080p, project_3d_to_screen
from mayday_pfn.viz.scene_overlays import (
    SnowParticleField,
    inject_bimodal_ribbons,
    inject_flight_trails,
    inject_rotor_plumes_and_strike_fx,
)

__all__ = [
    "FrameDirective",
    "HUDFrameData",
    "SnowParticleField",
    "build_director_timeline",
    "composite_hud_1080p",
    "inject_bimodal_ribbons",
    "inject_flight_trails",
    "inject_rotor_plumes_and_strike_fx",
]
