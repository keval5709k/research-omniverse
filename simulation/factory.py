"""Lightweight Smart Factory geometry, obstacle blockage, and reflection model.

Note: On macOS / non-RTX machines this provides deterministic 2D/3D ray-box
intersection geometry (LoS/NLoS and specular/scattered obstacle reflectors) so
the ISAC signal processing pipeline can run locally without NVIDIA Isaac Sim.
For full 3D RTX physics and LiDAR simulation on an NVIDIA Linux/Windows RTX
workstation, see `simulation/isaac_sim_app.py`.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import math

from config import FactoryConfig


@dataclass
class Obstacle:
    """Axis-aligned static factory obstacle (machine, rack, or cell)."""

    name: str
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    height: float
    rcs_m2: float

    @property
    def center(self) -> Tuple[float, float]:
        return (0.5 * (self.x_min + self.x_max), 0.5 * (self.y_min + self.y_max))

    def contains_point(self, x: float, y: float, margin: float = 0.0) -> bool:
        return (
            (self.x_min - margin) <= x <= (self.x_max + margin)
            and (self.y_min - margin) <= y <= (self.y_max + margin)
        )

    def intersects_segment(
        self, p1: Tuple[float, float], p2: Tuple[float, float]
    ) -> bool:
        """Slab-method 2D segment vs AABB intersection test."""
        x1, y1 = p1
        x2, y2 = p2
        dx = x2 - x1
        dy = y2 - y1

        t_min = 0.0
        t_max = 1.0

        for p, q_min, q_max in (
            (dx, self.x_min - x1, self.x_max - x1),
            (dy, self.y_min - y1, self.y_max - y1),
        ):
            if abs(p) < 1e-12:
                # Segment parallel to slab
                if q_min > 0.0 or q_max < 0.0:
                    return False
            else:
                inv_p = 1.0 / p
                t1 = q_min * inv_p
                t2 = q_max * inv_p
                if t1 > t2:
                    t1, t2 = t2, t1
                t_min = max(t_min, t1)
                t_max = min(t_max, t2)
                if t_min > t_max:
                    return False
        return True

    def nearest_reflection_point(
        self, bs_xy: Tuple[float, float]
    ) -> Tuple[float, float]:
        """Closest point on the obstacle boundary facing the Base Station."""
        bx, by = bs_xy
        cx = min(max(bx, self.x_min), self.x_max)
        cy = min(max(by, self.y_min), self.y_max)
        return (cx, cy)


@dataclass
class ScattererInfo:
    """Physical reflector seen by the Base Station radar."""

    name: str
    position_xy: Tuple[float, float]
    range_m: float
    angle_rad: float
    rcs_m2: float
    is_los: bool


class SmartFactory:
    """Manages factory floor bounds, static obstacles, and LoS/NLoS geometry."""

    def __init__(self, cfg: FactoryConfig):
        self.cfg = cfg
        self.width = cfg.width
        self.height = cfg.height
        self.bs_pos_3d = cfg.bs_position
        self.bs_xy = (cfg.bs_position[0], cfg.bs_position[1])
        self.obstacles: List[Obstacle] = [
            Obstacle(*obs) for obs in cfg.obstacles
        ]

    def check_los(self, target_xy: Tuple[float, float]) -> Tuple[bool, Optional[str]]:
        """Return (is_los, blocking_obstacle_name) between BS and target."""
        for obs in self.obstacles:
            if obs.intersects_segment(self.bs_xy, target_xy):
                return False, obs.name
        return True, None

    def bs_polar(self, target_xy: Tuple[float, float]) -> Tuple[float, float]:
        """Return (2D range in meters, angle in radians in [-pi, pi]) from BS."""
        dx = target_xy[0] - self.bs_xy[0]
        dy = target_xy[1] - self.bs_xy[1]
        return math.hypot(dx, dy), math.atan2(dy, dx)

    def get_static_scatterers(self) -> List[ScattererInfo]:
        """Return static factory obstacle reflection points visible to BS."""
        scatterers: List[ScattererInfo] = []
        for obs in self.obstacles:
            ref_xy = obs.nearest_reflection_point(self.bs_xy)
            rng, ang = self.bs_polar(ref_xy)
            # Check if another obstacle sits strictly between BS and this reflection point
            blocked = False
            for other in self.obstacles:
                if other.name == obs.name:
                    continue
                if other.intersects_segment(self.bs_xy, ref_xy):
                    blocked = True
                    break
            scatterers.append(
                ScattererInfo(
                    name=obs.name,
                    position_xy=ref_xy,
                    range_m=rng,
                    angle_rad=ang,
                    rcs_m2=obs.rcs_m2,
                    is_los=not blocked,
                )
            )
        return scatterers

    def get_wall_bounce_point(
        self, target_xy: Tuple[float, float]
    ) -> Optional[Tuple[float, float, float]]:
        """Compute a simple specular top/bottom factory wall multipath bounce.

        Returns (bounce_x, bounce_y, total_one_way_path_m) for the shorter of the
        top (y=height) or bottom (y=0) wall reflections.
        """
        bx, by = self.bs_xy
        tx, ty = target_xy

        # Mirror target across bottom wall (y = 0) and top wall (y = H)
        cand_bottom = (bx + (tx - bx) * (by / (by + ty + 1e-9)), 0.0)
        d_bottom = math.hypot(cand_bottom[0] - bx, cand_bottom[1] - by) + math.hypot(
            tx - cand_bottom[0], ty - cand_bottom[1]
        )

        dy_bs = self.height - by
        dy_tx = self.height - ty
        cand_top = (
            bx + (tx - bx) * (dy_bs / (dy_bs + dy_tx + 1e-9)),
            self.height,
        )
        d_top = math.hypot(cand_top[0] - bx, cand_top[1] - by) + math.hypot(
            tx - cand_top[0], ty - cand_top[1]
        )

        if d_bottom <= d_top:
            return (cand_bottom[0], cand_bottom[1], d_bottom)
        return (cand_top[0], cand_top[1], d_top)
