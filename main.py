"""Main coordinator for the Smart Factory ISAC simulation prototype."""

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List
import numpy as np

from config import SimulationConfig
from isac.channel import get_channel_model
from isac.communication import CommTransceiver
from isac.sensing import RadarSensingProcessor
from isac.waveform import ISACWaveform
from simulation.factory import SmartFactory
from simulation.robot import AGVRobot


def run_simulation(
    backend: str = "auto",
    max_steps: int = 120,
    make_animation: bool = True,
    live_gui: bool = False,
    verbose: bool = True,
) -> Dict[str, object]:
    """Execute the end-to-end Smart Factory ISAC simulation loop."""
    import matplotlib
    if not live_gui:
        matplotlib.use("Agg")

    from visualization.plots import (
        LiveISACVisualizer,
        create_factory_animation,
        plot_actual_vs_estimated,
        plot_position_error_over_time,
        plot_range_angle_snapshot,
        plot_snr_vs_distance,
    )

    cfg = SimulationConfig(channel_backend=backend)
    out_dir = Path(cfg.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Initialize factory environment, AGV, and ISAC transceiver components
    factory = SmartFactory(cfg.factory)
    robot = AGVRobot(cfg.robot)
    waveform = ISACWaveform(cfg.isac)
    channel = get_channel_model(cfg.channel_backend, cfg.isac, factory)
    radar = RadarSensingProcessor(
        cfg.isac,
        bs_xy=factory.bs_xy,
        max_factory_range_m=math.hypot(factory.width, factory.height) + 4.0,
    )
    comm = CommTransceiver(cfg.isac, waveform)
    live_viz = LiveISACVisualizer(factory) if live_gui else None

    alloc = waveform.allocation.summary()
    if verbose:
        print("=" * 74)
        print("Smart Factory Integrated Sensing and Communication (ISAC) Prototype")
        print("=" * 74)
        print(f"Channel Backend       : {channel.backend_name}")
        print(f"Carrier / Bandwidth   : {cfg.isac.carrier_freq/1e9:.1f} GHz / {waveform.bandwidth_hz/1e6:.2f} MHz")
        print(
            f"Shared OFDM Grid      : {cfg.isac.num_ofdm_symbols} symbols x "
            f"{cfg.isac.num_subcarriers} subcarriers ({int(alloc['total_res'])} REs)"
        )
        print(
            f"Resource Allocation   : Sensing = {alloc['sensing_fraction']*100:.1f}% "
            f"({int(alloc['sensing_res'])} REs) | "
            f"Comm = {alloc['comm_fraction']*100:.1f}% "
            f"({int(alloc['comm_data_res'])} data + {int(alloc['comm_pilot_res'])} pilot REs)"
        )
        print("-" * 74)
        print(
            f"{'Step':>4} {'Time':>5} {'Link':<6} {'TrueD':>6} {'EstD':>6} "
            f"{'SNR':>6} {'Pkt':>4} {'PSR%':>6} {'PosErr':>7} {'ObsDet':>6}"
        )
        print("-" * 74)

    records: List[Dict] = []
    mid_snapshot = None
    total_pkts = 0
    ok_pkts = 0

    state = robot.reset()
    for step_idx in range(max_steps):
        if step_idx > 0:
            state = robot.step()

        # Build exactly one ISAC frame, then propagate its time-domain samples.
        shared_frame = comm.build_shared_frame(state)
        ch_out = channel.simulate_step(
            robot_state=state,
            tx_waveform=shared_frame.tx_waveform,
            waveform=waveform,
        )

        # Sensing and communications now consume receive waveforms from that same frame.
        sens_est = radar.estimate(
            radar_echo_waveforms=ch_out.radar_echo_waveforms,
            sensing_pilots=waveform.sensing_pilots,
            waveform=waveform,
        )

        comm_res = comm.receive_shared_frame(
            frame=shared_frame,
            rx_waveform=ch_out.comm_rx_waveform,
            noise_var_comm=ch_out.noise_var_comm,
        )

        # Step 5 & 6: Evaluate estimation accuracy against ground truth (post-estimation only)
        pos_error_m = math.hypot(sens_est.est_x - state.x, sens_est.est_y - state.y)
        true_angle_rad = math.atan2(state.y - factory.bs_xy[1], state.x - factory.bs_xy[0])
        total_pkts += 1
        if comm_res.packet_success:
            ok_pkts += 1
        cum_psr_pct = 100.0 * ok_pkts / total_pkts

        record = {
            "step_idx": state.step_idx,
            "time_s": round(state.time_s, 3),
            "status": state.status,
            "is_los": ch_out.is_los,
            "blocking_obstacle": ch_out.blocking_obstacle or "",
            "true_x": state.x,
            "true_y": state.y,
            "est_x": sens_est.est_x,
            "est_y": sens_est.est_y,
            "true_distance_m": ch_out.true_distance_m,
            "est_distance_m": sens_est.est_range_m,
            "true_angle_rad": true_angle_rad,
            "est_angle_rad": sens_est.est_angle_rad,
            "est_radial_vel_mps": sens_est.est_radial_vel_mps,
            "pos_error_m": pos_error_m,
            "comm_snr_db": ch_out.comm_snr_db,
            "echo_snr_db": sens_est.echo_snr_db,
            "packet_success": comm_res.packet_success,
            "bit_error_rate": comm_res.bit_error_rate,
            "cum_packet_success_pct": cum_psr_pct,
            "num_detected_obstacles": len(sens_est.detected_obstacles),
            "detected_obstacles": [
                {
                    "x": o.x,
                    "y": o.y,
                    "range_m": o.range_m,
                    "angle_deg": math.degrees(o.angle_rad),
                    "snr_db": o.peak_snr_db,
                }
                for o in sens_est.detected_obstacles
            ],
        }
        records.append(record)

        if step_idx == 25 or (mid_snapshot is None and not ch_out.is_los):
            mid_snapshot = (
                sens_est.range_axis_m,
                sens_est.angle_axis_rad,
                sens_est.range_angle_map_db,
                ch_out.true_distance_m,
                true_angle_rad,
                sens_est.est_range_m,
                sens_est.est_angle_rad,
            )

        if verbose and (step_idx % 4 == 0 or not ch_out.is_los or state.status == "ARRIVED"):
            link_str = "LoS" if ch_out.is_los else "NLoS"
            pkt_str = "OK" if comm_res.packet_success else "ERR"
            print(
                f"{state.step_idx:4d} {state.time_s:5.2f} {link_str:<6} "
                f"{ch_out.true_distance_m:6.2f} {sens_est.est_range_m:6.2f} "
                f"{ch_out.comm_snr_db:6.1f} {pkt_str:>4} {cum_psr_pct:6.1f} "
                f"{pos_error_m:7.3f} {len(sens_est.detected_obstacles):6d}"
            )

        if live_viz is not None:
            live_viz.update(record)

        if state.status == "ARRIVED":
            break

    # Save CSV & JSON logs
    csv_path = out_dir / "simulation_metrics.csv"
    csv_fields = [k for k in records[0].keys() if k != "detected_obstacles"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r[k] for k in csv_fields})

    # Generate required plots
    p_traj = plot_actual_vs_estimated(records, factory, out_dir)
    p_snr = plot_snr_vs_distance(records, out_dir)
    p_err = plot_position_error_over_time(records, out_dir)
    generated_files = [str(csv_path), str(p_traj), str(p_snr), str(p_err)]

    if mid_snapshot is not None:
        r_ax, a_ax, ra_db, tr, ta, er, ea = mid_snapshot
        p_ra = plot_range_angle_snapshot(ra_db, r_ax, a_ax, tr, ta, er, ea, out_dir)
        generated_files.append(str(p_ra))

    if make_animation:
        p_gif = create_factory_animation(records, factory, out_dir)
        generated_files.append(str(p_gif))

    los_errs = [r["pos_error_m"] for r in records if r["is_los"]]
    nlos_errs = [r["pos_error_m"] for r in records if not r["is_los"]]
    summary = {
        "channel_backend": channel.backend_name,
        "total_steps": len(records),
        "mean_pos_error_m": float(np.mean([r["pos_error_m"] for r in records])),
        "rmse_pos_error_m": float(np.sqrt(np.mean([r["pos_error_m"] ** 2 for r in records]))),
        "los_mean_pos_error_m": float(np.mean(los_errs)) if los_errs else None,
        "nlos_mean_pos_error_m": float(np.mean(nlos_errs)) if nlos_errs else None,
        "mean_comm_snr_db": float(np.mean([r["comm_snr_db"] for r in records])),
        "packet_success_rate_pct": 100.0 * ok_pkts / max(total_pkts, 1),
        "los_steps": len(los_errs),
        "nlos_steps": len(nlos_errs),
        "generated_files": generated_files,
    }

    summary_path = out_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if verbose:
        print("-" * 74)
        print("Simulation Summary:")
        print(f"  Steps simulated         : {summary['total_steps']} (LoS={summary['los_steps']}, NLoS={summary['nlos_steps']})")
        print(f"  Overall Mean Pos Error  : {summary['mean_pos_error_m']:.3f} m (RMSE: {summary['rmse_pos_error_m']:.3f} m)")
        if summary["los_mean_pos_error_m"] is not None:
            print(f"  LoS Mean Pos Error      : {summary['los_mean_pos_error_m']:.3f} m")
        if summary["nlos_mean_pos_error_m"] is not None:
            print(f"  NLoS Mean Pos Error     : {summary['nlos_mean_pos_error_m']:.3f} m")
        print(f"  Mean Comm SNR           : {summary['mean_comm_snr_db']:.2f} dB")
        print(f"  Packet Success Rate     : {summary['packet_success_rate_pct']:.1f}%")
        print(f"  Outputs saved to        : {out_dir.resolve()}")
        print("=" * 74)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Smart Factory ISAC Simulation Prototype"
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "local_lightweight", "nvidia_sionna"],
        default="auto",
        help="Channel backend ('nvidia_sionna' requires Sionna installed).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=120,
        help="Maximum AGV simulation steps.",
    )
    parser.add_argument(
        "--no-gif",
        action="store_true",
        help="Skip animated GIF generation for faster execution.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Open a live interactive Matplotlib dashboard while simulating.",
    )
    args = parser.parse_args()
    summary = run_simulation(
        backend=args.backend,
        max_steps=args.max_steps,
        make_animation=not args.no_gif,
        live_gui=args.live,
        verbose=True,
    )
    if args.live:
        import matplotlib.pyplot as plt
        print("Close the live visualization window to exit.")
        plt.ioff()
        plt.show()


if __name__ == "__main__":
    main()
