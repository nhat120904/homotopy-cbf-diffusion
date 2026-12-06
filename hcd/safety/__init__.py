"""Contingent multi-agent, static-obstacle, and drivable-area CBF-QP safety shield."""

from hcd.safety.contingent_cbf import (
    CBFConfig,
    CBFShieldResult,
    SceneObstacles,
    extract_scene_obstacles,
    shield_trajectory_cbf_qp,
)

__all__ = [
    "CBFConfig",
    "CBFShieldResult",
    "SceneObstacles",
    "extract_scene_obstacles",
    "shield_trajectory_cbf_qp",
]
