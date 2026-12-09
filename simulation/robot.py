"""Autonomous Ground Vehicle (AGV) differential-drive kinematics model."""

from dataclasses import dataclass
from typing import List, Tuple
import math

from config import RobotConfig


@dataclass
class RobotState:
    """Instantaneous physical state of the AGV."""

    step_idx: int
    time_s: float
    x: float
    y: float
    heading_rad: float
    vx: float
    vy: float
    speed: float
    status: str  # "MOVING", "TURNING", "ARRIVED"


class AGVRobot:
    """Waypoint-following differential-drive AGV inside the smart factory."""

    def __init__(self, cfg: RobotConfig):
        self.cfg = cfg
        self.waypoints: List[Tuple[float, float]] = list(cfg.waypoints)
        self.reset()

    def reset(self) -> RobotState:
        self.step_idx = 0
        self.time_s = 0.0
        self.x, self.y = self.waypoints[0]
        if len(self.waypoints) > 1:
            dx = self.waypoints[1][0] - self.x
            dy = self.waypoints[1][1] - self.y
            self.heading_rad = math.atan2(dy, dx)
        else:
            self.heading_rad = 0.0
        self.waypoint_idx = 1 if len(self.waypoints) > 1 else 0
        self.arrived = False
        init_speed = self.cfg.nominal_speed if len(self.waypoints) > 1 else 0.0
        vx = init_speed * math.cos(self.heading_rad)
        vy = init_speed * math.sin(self.heading_rad)
        return self.get_state(vx=vx, vy=vy, speed=init_speed, status="MOVING")

    def get_state(
        self, vx: float, vy: float, speed: float, status: str
    ) -> RobotState:
        return RobotState(
            step_idx=self.step_idx,
            time_s=self.time_s,
            x=self.x,
            y=self.y,
            heading_rad=self.heading_rad,
            vx=vx,
            vy=vy,
            speed=speed,
            status=status,
        )

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

    def step(self) -> RobotState:
        """Advance the AGV kinematics by one simulation time step `cfg.dt`."""
        dt = self.cfg.dt
        self.step_idx += 1
        self.time_s += dt

        if self.arrived or self.waypoint_idx >= len(self.waypoints):
            self.arrived = True
            return self.get_state(vx=0.0, vy=0.0, speed=0.0, status="ARRIVED")

        tx, ty = self.waypoints[self.waypoint_idx]
        dx = tx - self.x
        dy = ty - self.y
        dist = math.hypot(dx, dy)

        # Advance waypoint when within arrival tolerance
        while dist < 0.25 and self.waypoint_idx < len(self.waypoints) - 1:
            self.waypoint_idx += 1
            tx, ty = self.waypoints[self.waypoint_idx]
            dx = tx - self.x
            dy = ty - self.y
            dist = math.hypot(dx, dy)

        if dist < 0.20 and self.waypoint_idx == len(self.waypoints) - 1:
            self.x, self.y = tx, ty
            self.arrived = True
            return self.get_state(vx=0.0, vy=0.0, speed=0.0, status="ARRIVED")

        desired_heading = math.atan2(dy, dx)
        heading_err = self._wrap_angle(desired_heading - self.heading_rad)

        max_turn = self.cfg.max_angular_rate * dt
        turn = max(-max_turn, min(max_turn, heading_err))
        self.heading_rad = self._wrap_angle(self.heading_rad + turn)

        # Slow down smoothly when turning sharply or approaching the final goal
        turn_scale = max(0.35, math.cos(min(abs(heading_err), math.pi / 2.0)))
        step_dist = min(dist, self.cfg.nominal_speed * turn_scale * dt)
        speed = step_dist / dt

        vx = speed * math.cos(self.heading_rad)
        vy = speed * math.sin(self.heading_rad)
        self.x += vx * dt
        self.y += vy * dt

        status = "TURNING" if abs(heading_err) > 0.25 else "MOVING"
        return self.get_state(vx=vx, vy=vy, speed=speed, status=status)
