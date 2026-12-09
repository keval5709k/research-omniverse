"""Standalone NVIDIA Isaac Sim Smart Factory + AGV runner.

HARDWARE / OS COMPATIBILITY NOTE:
    NVIDIA Isaac Sim requires Ubuntu 22.04/24.04 (x64) or Windows 11 with an
    NVIDIA RTX GPU (>= 16 GB VRAM) and must be executed using Isaac Sim's
    bundled Python (e.g., `./python.sh simulation/isaac_sim_app.py`).
    It CANNOT run natively on macOS Apple Silicon.

When run on a supported NVIDIA Isaac Sim workstation, this script:
1. Launches Isaac Sim (`SimulationApp`) and initializes a metric `World`.
2. Creates the Smart Factory floor, Base Station beacon, and static obstacles
   matching `config.FactoryConfig`.
3. Spawns a differential-drive mobile robot (`WheeledRobot` / Jetbot) with an
   RTX LiDAR sensor (`IsaacSensorCreateRtxLidar`).
4. Drives the AGV along the configured factory waypoints via `DifferentialController`.
5. Exports timestamped ground-truth pose & velocity frames to
   `results/isaac_sim_trajectory.json`, which `main.py` or Sionna RT can ingest
   for ISAC channel and sensing processing.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

# Allow running directly from project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import SimulationConfig  # noqa: E402


def run_isaac_sim(headless: bool = True, max_steps: int = 300) -> Path:
    """Launch the Omniverse factory and run the normal waypoint-following AGV.

    The output is a JSON trajectory compatible with the ISAC pipeline. This is
    deliberately a rule-based AGV: no DRL, Transformer, or LLM is required to
    make the physical factory demonstration work.
    """
    try:
        from isaacsim import SimulationApp
    except ImportError as exc:
        raise RuntimeError(
            "NVIDIA Isaac Sim ('isaacsim') is not installed in this environment. "
            "Run this script on an NVIDIA RTX Linux/Windows workstation using "
            "Isaac Sim's python.sh launcher."
        ) from exc

    # SimulationApp MUST be instantiated before importing omni / isaacsim modules
    # Single-GPU rendering is the most stable default for RTX LiDAR.
    simulation_app = SimulationApp({"headless": headless, "multi_gpu": False})

    import carb
    import numpy as np
    import omni.kit.commands
    import omni.replicator.core as rep
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import FixedCuboid
    from isaacsim.core.utils.stage import add_reference_to_stage
    from isaacsim.robot.wheeled_robots.controllers.differential_controller import (
        DifferentialController,
    )
    from isaacsim.robot.wheeled_robots.robots import WheeledRobot
    from isaacsim.storage.native import get_assets_root_path
    from pxr import Gf

    cfg = SimulationConfig()
    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    # Visible factory boundary walls. The local geometry and Isaac scene now
    # represent the same 20 m x 14 m work area.
    wall_thickness = 0.16
    wall_height = 3.6
    for name, position, scale in (
        ("SouthWall", (cfg.factory.width / 2, 0.0, wall_height / 2), (cfg.factory.width, wall_thickness, wall_height)),
        ("NorthWall", (cfg.factory.width / 2, cfg.factory.height, wall_height / 2), (cfg.factory.width, wall_thickness, wall_height)),
        ("WestWall", (0.0, cfg.factory.height / 2, wall_height / 2), (wall_thickness, cfg.factory.height, wall_height)),
        ("EastWall", (cfg.factory.width, cfg.factory.height / 2, wall_height / 2), (wall_thickness, cfg.factory.height, wall_height)),
    ):
        world.scene.add(
            FixedCuboid(
                prim_path=f"/World/Factory/{name}",
                name=name,
                position=np.array(position),
                scale=np.array(scale),
                color=np.array([0.22, 0.24, 0.28]),
            )
        )

    # 1. Build Static Factory Obstacles matching config.FactoryConfig
    for name, x_min, y_min, x_max, y_max, height, _rcs in cfg.factory.obstacles:
        cx = 0.5 * (x_min + x_max)
        cy = 0.5 * (y_min + y_max)
        sx = x_max - x_min
        sy = y_max - y_min
        world.scene.add(
            FixedCuboid(
                prim_path=f"/World/Obstacles/{name}",
                name=name,
                position=np.array([cx, cy, 0.5 * height]),
                scale=np.array([sx, sy, height]),
                color=np.array([0.45, 0.48, 0.52]),
            )
        )

    # 2. Add Fixed 6G Base Station Pole/Transceiver
    bs_x, bs_y, bs_z = cfg.factory.bs_position
    world.scene.add(
        FixedCuboid(
            prim_path="/World/BaseStation",
            name="BaseStation_6G",
            position=np.array([bs_x, bs_y, 0.5 * bs_z]),
            scale=np.array([0.4, 0.4, bs_z]),
            color=np.array([0.1, 0.5, 0.9]),
        )
    )

    # 3. Load Differential-Drive AGV (Jetbot USD asset)
    assets_root_path = get_assets_root_path()
    if assets_root_path is None:
        carb.log_error("Could not locate Isaac Sim assets root path.")
        simulation_app.close()
        raise RuntimeError("Isaac Sim assets could not be located.")

    robot_usd = assets_root_path + "/Isaac/Robots/Jetbot/jetbot.usd"
    robot_prim_path = "/World/AGV_Robot"
    add_reference_to_stage(usd_path=robot_usd, prim_path=robot_prim_path)

    start_x, start_y = cfg.robot.start_pos
    agv = world.scene.add(
        WheeledRobot(
            prim_path=robot_prim_path,
            name="factory_agv",
            wheel_dof_names=["left_wheel_joint", "right_wheel_joint"],
            create_robot=True,
            position=np.array([start_x, start_y, 0.05]),
        )
    )

    # 4. Attach RTX LiDAR sensor for local obstacle perception
    _, lidar_sensor = omni.kit.commands.execute(
        "IsaacSensorCreateRtxLidar",
        path=f"{robot_prim_path}/chassis/rtx_lidar",
        parent=None,
        config="Example_Rotary",
        translation=(0.0, 0.0, 0.12),
        orientation=Gf.Quatd(1.0, 0.0, 0.0, 0.0),
    )
    rep.create.render_product(lidar_sensor.GetPath(), [1, 1])

    controller = DifferentialController(
        name="agv_diff_controller",
        wheel_base=0.1125,
        wheel_radius=0.03,
    )

    world.reset()
    # Give the referenced USD asset time to initialize its articulation.
    for _ in range(8):
        world.step(render=not headless)
    waypoints = list(cfg.robot.waypoints)
    wp_idx = 1
    trajectory_log = []

    for step_idx in range(max_steps):
        world.step(render=not headless)
        pos, quat = agv.get_world_pose()
        lin_vel = agv.get_linear_velocity()
        x, y = float(pos[0]), float(pos[1])

        # Quaternion (w, x, y, z) -> yaw
        qw, qx, qy, qz = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

        tx, ty = waypoints[wp_idx]
        dist = math.hypot(tx - x, ty - y)
        if dist < 0.35 and wp_idx < len(waypoints) - 1:
            wp_idx += 1
            tx, ty = waypoints[wp_idx]
            dist = math.hypot(tx - x, ty - y)

        if dist < 0.25 and wp_idx == len(waypoints) - 1:
            v_cmd, w_cmd = 0.0, 0.0
            status = "ARRIVED"
        else:
            desired_yaw = math.atan2(ty - y, tx - x)
            yaw_err = (desired_yaw - yaw + math.pi) % (2.0 * math.pi) - math.pi
            v_cmd = min(cfg.robot.nominal_speed, 0.6) * max(0.2, math.cos(yaw_err))
            w_cmd = max(-cfg.robot.max_angular_rate, min(cfg.robot.max_angular_rate, 2.0 * yaw_err))
            status = "TURNING" if abs(yaw_err) > 0.25 else "MOVING"

        agv.apply_wheel_actions(controller.forward(command=[v_cmd, w_cmd]))

        trajectory_log.append(
            {
                "step_idx": step_idx,
                "time_s": float(world.current_time),
                "x": x,
                "y": y,
                "heading_rad": yaw,
                "vx": float(lin_vel[0]),
                "vy": float(lin_vel[1]),
                "speed": float(math.hypot(lin_vel[0], lin_vel[1])),
                "status": status,
                "waypoint_index": wp_idx,
            }
        )
        if status == "ARRIVED":
            break

    os.makedirs(PROJECT_ROOT / cfg.results_dir, exist_ok=True)
    out_path = PROJECT_ROOT / cfg.results_dir / "isaac_sim_trajectory.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(trajectory_log, f, indent=2)
    print(f"Saved Isaac Sim trajectory ({len(trajectory_log)} frames) to {out_path}")

    simulation_app.close()
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Omniverse Smart Factory AGV simulation")
    parser.add_argument("--gui", action="store_true", help="Show the Isaac Sim viewport.")
    parser.add_argument("--max-steps", type=int, default=300, help="Maximum physics steps.")
    args = parser.parse_args()
    run_isaac_sim(headless=not args.gui, max_steps=args.max_steps)
