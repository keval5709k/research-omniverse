"""Plotting and animated visualization for the Smart Factory ISAC prototype."""

from pathlib import Path
from typing import Dict, List
import math
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

from simulation.factory import SmartFactory


def _draw_factory_base(ax: plt.Axes, factory: SmartFactory) -> None:
    """Draw factory floor boundaries, obstacles, and Base Station."""
    ax.set_xlim(0.0, factory.width)
    ax.set_ylim(0.0, factory.height)
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("#f7f9fc")
    ax.grid(True, linestyle="--", alpha=0.35, color="#9aa5b1")

    for obs in factory.obstacles:
        rect = patches.Rectangle(
            (obs.x_min, obs.y_min),
            obs.x_max - obs.x_min,
            obs.y_max - obs.y_min,
            linewidth=1.3,
            edgecolor="#334e68",
            facecolor="#bcccdc",
            alpha=0.85,
            zorder=2,
        )
        ax.add_patch(rect)
        cx, cy = obs.center
        ax.text(
            cx,
            cy,
            obs.name.replace("_", "\n"),
            ha="center",
            va="center",
            fontsize=7.5,
            fontweight="bold",
            color="#102a43",
            zorder=3,
        )

    bx, by = factory.bs_xy
    ax.scatter(
        [bx],
        [by],
        marker="^",
        s=200,
        color="#d64545",
        edgecolor="#610404",
        linewidth=1.2,
        zorder=6,
        label="6G ISAC Base Station",
    )


def plot_actual_vs_estimated(
    records: List[Dict],
    factory: SmartFactory,
    out_dir: Path,
) -> Path:
    """Plot factory environment, actual vs estimated trajectory, and reflections."""
    fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=140)
    _draw_factory_base(ax, factory)

    true_x = np.array([r["true_x"] for r in records])
    true_y = np.array([r["true_y"] for r in records])
    est_x = np.array([r["est_x"] for r in records])
    est_y = np.array([r["est_y"] for r in records])
    los_flags = np.array([r["is_los"] for r in records], dtype=bool)

    ax.plot(
        true_x,
        true_y,
        color="#1f77b4",
        linewidth=2.3,
        label="Actual AGV Trajectory",
        zorder=4,
    )
    ax.scatter(
        est_x[los_flags],
        est_y[los_flags],
        c="#2ca02c",
        s=32,
        alpha=0.85,
        label="Estimated Position (LoS)",
        zorder=5,
    )
    if np.any(~los_flags):
        ax.scatter(
            est_x[~los_flags],
            est_y[~los_flags],
            c="#ff7f0e",
            marker="x",
            s=45,
            linewidth=1.5,
            label="Estimated Position (NLoS)",
            zorder=5,
        )

    # Plot detected static obstacle reflection points from the final frame
    last_obs = records[-1].get("detected_obstacles", [])
    if last_obs:
        ox = [o["x"] for o in last_obs]
        oy = [o["y"] for o in last_obs]
        ax.scatter(
            ox,
            oy,
            marker="D",
            s=55,
            color="#9b59b6",
            edgecolor="white",
            linewidth=0.8,
            label="Radar Obstacle Reflections",
            zorder=6,
        )

    # Draw sample wireless link & reflection rays for selected frames
    bx, by = factory.bs_xy
    sample_indices = np.linspace(0, len(records) - 1, min(7, len(records)), dtype=int)
    for idx in sample_indices:
        r = records[idx]
        color = "#2ca02c" if r["is_los"] else "#d64545"
        ax.plot(
            [bx, r["true_x"]],
            [by, r["true_y"]],
            linestyle=":",
            linewidth=1.0,
            color=color,
            alpha=0.55,
            zorder=3,
        )

    mean_err = float(np.mean([r["pos_error_m"] for r in records]))
    psr = 100.0 * float(np.mean([r["packet_success"] for r in records]))
    mean_snr = float(np.mean([r["comm_snr_db"] for r in records]))
    summary_txt = (
        f"Mean Pos Error: {mean_err:.2f} m\n"
        f"Mean Comm SNR: {mean_snr:.1f} dB\n"
        f"Packet Success: {psr:.1f}%"
    )
    ax.text(
        0.02,
        0.97,
        summary_txt,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#bcccdc", alpha=0.92),
        zorder=8,
    )

    ax.set_title("Smart Factory ISAC: Actual vs. Radar-Estimated AGV Position", fontsize=12, fontweight="bold")
    ax.set_xlabel("Factory X (m)")
    ax.set_ylabel("Factory Y (m)")
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.93)
    plt.tight_layout()

    out_path = out_dir / "actual_vs_estimated_position.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_snr_vs_distance(records: List[Dict], out_dir: Path) -> Path:
    """Plot Communication SNR vs True BS-AGV Distance colored by LoS/NLoS."""
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=140)
    dist = np.array([r["true_distance_m"] for r in records])
    snr = np.array([r["comm_snr_db"] for r in records])
    los = np.array([r["is_los"] for r in records], dtype=bool)
    pkt_ok = np.array([r["packet_success"] for r in records], dtype=bool)

    ax.scatter(
        dist[los & pkt_ok],
        snr[los & pkt_ok],
        c="#2ca02c",
        s=42,
        label="LoS (Packet OK)",
        zorder=4,
    )
    if np.any(~los & pkt_ok):
        ax.scatter(
            dist[~los & pkt_ok],
            snr[~los & pkt_ok],
            c="#ff7f0e",
            s=46,
            marker="^",
            label="NLoS (Packet OK)",
            zorder=4,
        )
    if np.any(~pkt_ok):
        ax.scatter(
            dist[~pkt_ok],
            snr[~pkt_ok],
            c="#d62728",
            s=65,
            marker="X",
            label="Packet Error (CRC Fail)",
            zorder=5,
        )

    ax.plot(dist, snr, color="#486581", alpha=0.35, linewidth=1.0, zorder=2)
    ax.set_title("Communication SNR vs. Robot Distance from Base Station", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("True Distance from Base Station (m)")
    ax.set_ylabel("Communication SNR (dB)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", fontsize=9)
    plt.tight_layout()

    out_path = out_dir / "snr_vs_distance.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_position_error_over_time(records: List[Dict], out_dir: Path) -> Path:
    """Plot Sensing Position Error and Distance Estimate Error over time."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.0, 6.4), dpi=140, sharex=True)
    times = np.array([r["time_s"] for r in records])
    pos_err = np.array([r["pos_error_m"] for r in records])
    true_dist = np.array([r["true_distance_m"] for r in records])
    est_dist = np.array([r["est_distance_m"] for r in records])
    los = np.array([r["is_los"] for r in records], dtype=bool)

    # Shade NLoS intervals
    for i in range(len(times)):
        if not los[i]:
            t0 = times[i] - (times[1] - times[0]) * 0.5 if i > 0 else times[i]
            t1 = times[i] + (times[1] - times[0]) * 0.5 if i < len(times) - 1 else times[i]
            ax1.axvspan(t0, t1, color="#ffd8d8", alpha=0.55, zorder=1)
            ax2.axvspan(t0, t1, color="#ffd8d8", alpha=0.55, zorder=1)

    ax1.plot(times, pos_err, color="#1f77b4", linewidth=2.0, label="2D Position Error (m)")
    ax1.axhline(float(np.mean(pos_err)), color="#334e68", linestyle="--", linewidth=1.1, label=f"Mean = {np.mean(pos_err):.2f} m")
    ax1.set_ylabel("Position Error (m)")
    ax1.set_title("Sensing Position Estimation Error Over Time (Red Shading = NLoS)", fontsize=11.5, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=8.5)

    ax2.plot(times, true_dist, color="#102a43", linewidth=2.0, label="Actual BS-AGV Distance")
    ax2.plot(times, est_dist, color="#2ca02c", linestyle="--", linewidth=1.8, label="Radar-Estimated Distance")
    ax2.set_xlabel("Simulation Time (s)")
    ax2.set_ylabel("Distance (m)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    out_path = out_dir / "position_error_over_time.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_range_angle_snapshot(
    ra_db: np.ndarray,
    range_axis_m: np.ndarray,
    angle_axis_rad: np.ndarray,
    true_range_m: float,
    true_angle_rad: float,
    est_range_m: float,
    est_angle_rad: float,
    out_dir: Path,
) -> Path:
    """Plot a 2D Range-Angle radar spectrum snapshot at mid-trajectory."""
    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=140)
    ang_deg = np.rad2deg(angle_axis_rad)
    vmax = float(np.max(ra_db))
    vmin = vmax - 30.0

    im = ax.pcolormesh(
        range_axis_m,
        ang_deg,
        ra_db,
        shading="auto",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
    )
    fig.colorbar(im, ax=ax, label="Relative Echo Power (dB)")
    ax.scatter(
        [true_range_m],
        [math.degrees(true_angle_rad)],
        marker="o",
        s=90,
        facecolors="none",
        edgecolors="white",
        linewidth=2.0,
        label="True AGV (Range, AoA)",
    )
    ax.scatter(
        [est_range_m],
        [math.degrees(est_angle_rad)],
        marker="x",
        s=90,
        color="#ff4d4d",
        linewidth=2.2,
        label="Estimated Peak",
    )
    ax.set_title("OFDM ISAC Range-Angle Radar Spectrum (Mid-Trajectory Snapshot)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Range from Base Station (m)")
    ax.set_ylabel("Angle of Arrival (deg)")
    ax.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()

    out_path = out_dir / "sensing_range_angle_map.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def create_factory_animation(
    records: List[Dict],
    factory: SmartFactory,
    out_dir: Path,
) -> Path:
    """Create an animated GIF showing AGV motion, wireless link, reflections, and live metrics."""
    fig, ax = plt.subplots(figsize=(10.5, 6.6), dpi=110)
    _draw_factory_base(ax, factory)
    bx, by = factory.bs_xy

    true_trail, = ax.plot([], [], color="#1f77b4", linewidth=2.0, label="Actual Path", zorder=4)
    est_trail, = ax.plot([], [], color="#2ca02c", linestyle="--", linewidth=1.6, label="Estimated Path", zorder=4)
    agv_marker = ax.scatter([], [], s=130, color="#1f77b4", edgecolor="white", linewidth=1.2, zorder=7, label="Actual AGV")
    est_marker = ax.scatter([], [], s=110, marker="X", color="#2ca02c", zorder=7, label="Estimated AGV")
    link_line, = ax.plot([], [], linewidth=1.8, linestyle=":", zorder=5, label="Wireless Link (LoS/NLoS)")
    obs_refl_scatter = ax.scatter([], [], marker="D", s=45, color="#9b59b6", zorder=6, label="Obstacle Echoes")

    hud_text = ax.text(
        0.02,
        0.97,
        "",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.8,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#9aa5b1", alpha=0.93),
        zorder=9,
    )
    ax.set_title("Smart Factory ISAC Simulation (Live Playback)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Factory X (m)")
    ax.set_ylabel("Factory Y (m)")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.92)

    tx_hist, ty_hist, ex_hist, ey_hist = [], [], [], []

    def update(frame_idx: int):
        r = records[frame_idx]
        if frame_idx == 0:
            tx_hist.clear()
            ty_hist.clear()
            ex_hist.clear()
            ey_hist.clear()
        tx_hist.append(r["true_x"])
        ty_hist.append(r["true_y"])
        ex_hist.append(r["est_x"])
        ey_hist.append(r["est_y"])

        true_trail.set_data(tx_hist, ty_hist)
        est_trail.set_data(ex_hist, ey_hist)
        agv_marker.set_offsets([[r["true_x"], r["true_y"]]])
        est_marker.set_offsets([[r["est_x"], r["est_y"]]])

        link_line.set_data([bx, r["true_x"]], [by, r["true_y"]])
        link_line.set_color("#2ca02c" if r["is_los"] else "#d64545")

        det_obs = r.get("detected_obstacles", [])
        if det_obs:
            obs_refl_scatter.set_offsets([[o["x"], o["y"]] for o in det_obs])
        else:
            obs_refl_scatter.set_offsets(np.empty((0, 2)))

        cond = "LoS" if r["is_los"] else f"NLoS ({r['blocking_obstacle']})"
        pkt_str = "OK" if r["packet_success"] else "ERR"
        hud_text.set_text(
            f"Time: {r['time_s']:5.2f} s  | Link: {cond}\n"
            f"True Dist: {r['true_distance_m']:5.2f} m | Est Dist: {r['est_distance_m']:5.2f} m\n"
            f"Comm SNR:  {r['comm_snr_db']:5.1f} dB | Pkt: {pkt_str} ({r['cum_packet_success_pct']:5.1f}%)\n"
            f"Pos Error: {r['pos_error_m']:5.2f} m | Est Speed: {abs(r['est_radial_vel_mps']):4.2f} m/s"
        )
        return true_trail, est_trail, agv_marker, est_marker, link_line, obs_refl_scatter, hud_text

    # Subsample slightly if trajectory is long to keep GIF fast & compact
    frame_indices = list(range(0, len(records), 1))
    anim = FuncAnimation(fig, update, frames=frame_indices, interval=160, blit=False)
    out_path = out_dir / "isac_factory_animation.gif"
    anim.save(out_path, writer=PillowWriter(fps=6))
    plt.close(fig)
    return out_path


class LiveISACVisualizer:
    """Real-time interactive Matplotlib dashboard for `main.py --live`."""

    def __init__(self, factory: SmartFactory):
        self.factory = factory
        self.bx, self.by = factory.bs_xy

        plt.ion()
        self.fig = plt.figure(figsize=(13.5, 6.8), dpi=105)
        gs = self.fig.add_gridspec(2, 2, width_ratios=[1.55, 1.0], hspace=0.35, wspace=0.25)

        self.ax_map = self.fig.add_subplot(gs[:, 0])
        self.ax_snr = self.fig.add_subplot(gs[0, 1])
        self.ax_err = self.fig.add_subplot(gs[1, 1])

        _draw_factory_base(self.ax_map, factory)
        self.true_trail, = self.ax_map.plot([], [], color="#1f77b4", linewidth=2.0, label="Actual Path", zorder=4)
        self.est_trail, = self.ax_map.plot([], [], color="#2ca02c", linestyle="--", linewidth=1.6, label="Estimated Path", zorder=4)
        self.agv_dot = self.ax_map.scatter([], [], s=130, color="#1f77b4", edgecolor="white", linewidth=1.2, zorder=7, label="Actual AGV")
        self.est_dot = self.ax_map.scatter([], [], s=110, marker="X", color="#2ca02c", zorder=7, label="Estimated AGV")
        self.link_line, = self.ax_map.plot([], [], linewidth=1.8, linestyle=":", zorder=5, label="Wireless Link")
        self.obs_dots = self.ax_map.scatter([], [], marker="D", s=48, color="#9b59b6", zorder=6, label="Obstacle Echoes")
        self.refl_lines: List = []

        self.hud = self.ax_map.text(
            0.02,
            0.97,
            "",
            transform=self.ax_map.transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#9aa5b1", alpha=0.93),
            zorder=9,
        )
        self.ax_map.set_title("Smart Factory ISAC (Live Simulation)", fontsize=11.5, fontweight="bold")
        self.ax_map.set_xlabel("Factory X (m)")
        self.ax_map.set_ylabel("Factory Y (m)")
        self.ax_map.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

        # Live SNR subplot
        self.snr_line, = self.ax_snr.plot([], [], color="#1f77b4", linewidth=1.8)
        self.ax_snr.set_title("Communication SNR Over Time", fontsize=10.5, fontweight="bold")
        self.ax_snr.set_ylabel("SNR (dB)")
        self.ax_snr.grid(True, linestyle="--", alpha=0.4)

        # Live Position Error subplot
        self.err_line, = self.ax_err.plot([], [], color="#d64545", linewidth=1.8)
        self.ax_err.set_title("Position Estimation Error Over Time", fontsize=10.5, fontweight="bold")
        self.ax_err.set_xlabel("Time (s)")
        self.ax_err.set_ylabel("Error (m)")
        self.ax_err.grid(True, linestyle="--", alpha=0.4)

        self.times: List[float] = []
        self.snrs: List[float] = []
        self.errs: List[float] = []
        self.tx_hist: List[float] = []
        self.ty_hist: List[float] = []
        self.ex_hist: List[float] = []
        self.ey_hist: List[float] = []

    def update(self, record: Dict) -> None:
        self.times.append(record["time_s"])
        self.snrs.append(record["comm_snr_db"])
        self.errs.append(record["pos_error_m"])
        self.tx_hist.append(record["true_x"])
        self.ty_hist.append(record["true_y"])
        self.ex_hist.append(record["est_x"])
        self.ey_hist.append(record["est_y"])

        self.true_trail.set_data(self.tx_hist, self.ty_hist)
        self.est_trail.set_data(self.ex_hist, self.ey_hist)
        self.agv_dot.set_offsets([[record["true_x"], record["true_y"]]])
        self.est_dot.set_offsets([[record["est_x"], record["est_y"]]])

        self.link_line.set_data([self.bx, record["true_x"]], [self.by, record["true_y"]])
        self.link_line.set_color("#2ca02c" if record["is_los"] else "#d64545")

        # Update obstacle reflection rays & markers
        for ln in self.refl_lines:
            ln.remove()
        self.refl_lines.clear()

        det_obs = record.get("detected_obstacles", [])
        if det_obs:
            self.obs_dots.set_offsets([[o["x"], o["y"]] for o in det_obs])
            for o in det_obs:
                ln, = self.ax_map.plot(
                    [self.bx, o["x"]],
                    [self.by, o["y"]],
                    linestyle="--",
                    linewidth=0.8,
                    color="#9b59b6",
                    alpha=0.45,
                    zorder=3,
                )
                self.refl_lines.append(ln)
        else:
            self.obs_dots.set_offsets(np.empty((0, 2)))

        cond = "LoS" if record["is_los"] else f"NLoS ({record['blocking_obstacle']})"
        pkt_str = "OK" if record["packet_success"] else "ERR"
        self.hud.set_text(
            f"Time: {record['time_s']:5.2f} s  | Link: {cond}\n"
            f"True Dist: {record['true_distance_m']:5.2f} m | Est Dist: {record['est_distance_m']:5.2f} m\n"
            f"Comm SNR:  {record['comm_snr_db']:5.1f} dB | Pkt: {pkt_str} ({record['cum_packet_success_pct']:5.1f}%)\n"
            f"Pos Error: {record['pos_error_m']:5.2f} m | Est Vr: {abs(record['est_radial_vel_mps']):4.2f} m/s"
        )

        self.snr_line.set_data(self.times, self.snrs)
        self.ax_snr.relim()
        self.ax_snr.autoscale_view()

        self.err_line.set_data(self.times, self.errs)
        self.ax_err.relim()
        self.ax_err.autoscale_view()

        self.fig.canvas.draw_idle()
        plt.pause(0.06)

    def close(self) -> None:
        plt.ioff()
        plt.show()
