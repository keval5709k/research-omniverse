"""Verification tests for the Smart Factory ISAC prototype."""

import inspect
import math
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import SimulationConfig
from isac.channel import LocalLightweightChannel, get_channel_model
from isac.communication import (
    CommTransceiver,
    decode_telemetry_packet,
    encode_telemetry_packet,
)
from isac.sensing import RadarSensingProcessor
from isac.waveform import ISACWaveform
from simulation.factory import SmartFactory
from simulation.robot import AGVRobot, RobotState


class TestISACPrototype(unittest.TestCase):
    """Core unit & integration tests verifying sensing, comm, and honesty."""

    def test_ofdm_mod_demod_roundtrip(self):
        cfg = SimulationConfig()
        wf = ISACWaveform(cfg.isac)
        tx_syms = CommTransceiver.qpsk_modulate(
            encode_telemetry_packet(
                RobotState(1, 0.25, 5.0, 6.0, 0.0, 1.0, 0.0, 1.0, "MOVING")
            )
        )
        grid = wf.build_resource_grid(tx_syms)
        td = wf.modulate_time_domain(grid)
        rx_grid = wf.demodulate_time_domain(td)
        max_err = float(abs(rx_grid - grid).max())
        self.assertLess(max_err, 1e-10)

    def test_sensing_has_no_ground_truth_access(self):
        """Verify sensing takes only received waveforms and known references."""
        sig = inspect.signature(RadarSensingProcessor.estimate)
        params = list(sig.parameters.keys())
        self.assertEqual(
            params, ["self", "radar_echo_waveforms", "sensing_pilots", "waveform"]
        )

    def test_sensing_tracks_moving_agv_without_ground_truth(self):
        cfg = SimulationConfig()
        factory = SmartFactory(cfg.factory)
        wf = ISACWaveform(cfg.isac)
        ch = LocalLightweightChannel(cfg.isac, factory)
        radar = RadarSensingProcessor(cfg.isac, factory.bs_xy)

        # LoS moving AGV pose
        state = RobotState(5, 1.25, 6.2, 4.4, -0.4, 1.2, -0.5, 1.3, "MOVING")
        frame = CommTransceiver(cfg.isac, wf).build_shared_frame(state)
        ch_out = ch.simulate_step(state, frame.tx_waveform, wf)
        self.assertTrue(ch_out.is_los)

        est = radar.estimate(ch_out.radar_echo_waveforms, wf.sensing_pilots, wf)
        pos_err = math.hypot(est.est_x - state.x, est.est_y - state.y)
        self.assertLess(pos_err, 0.75)
        self.assertGreaterEqual(len(est.detected_obstacles), 1)

    def test_communication_packet_and_nlos_degradation(self):
        cfg = SimulationConfig()
        factory = SmartFactory(cfg.factory)
        wf = ISACWaveform(cfg.isac)
        ch = LocalLightweightChannel(cfg.isac, factory)
        comm = CommTransceiver(cfg.isac, wf)

        los_state = RobotState(2, 0.5, 5.5, 4.8, 0.0, 1.2, 0.0, 1.2, "MOVING")
        nlos_state = RobotState(10, 2.5, 10.6, 6.4, 0.5, 0.6, 1.1, 1.25, "MOVING")

        frame_los = comm.build_shared_frame(los_state)
        frame_nlos = comm.build_shared_frame(nlos_state)
        out_los = ch.simulate_step(los_state, frame_los.tx_waveform, wf)
        out_nlos = ch.simulate_step(nlos_state, frame_nlos.tx_waveform, wf)

        self.assertTrue(out_los.is_los)
        self.assertFalse(out_nlos.is_los)
        self.assertGreater(out_los.comm_snr_db, out_nlos.comm_snr_db + 10.0)

        res_los = comm.receive_shared_frame(
            frame_los, out_los.comm_rx_waveform, out_los.noise_var_comm
        )
        self.assertTrue(res_los.packet_success)
        self.assertEqual(res_los.decoded_payload["status"], "MOVING")

    def test_explicit_nvidia_sionna_does_not_silently_fallback(self):
        cfg = SimulationConfig()
        factory = SmartFactory(cfg.factory)
        try:
            import sionna  # noqa: F401
        except ImportError:
            with self.assertRaises(ImportError):
                get_channel_model("nvidia_sionna", cfg.isac, factory)

    def test_agv_avoids_obstacles(self):
        cfg = SimulationConfig()
        factory = SmartFactory(cfg.factory)
        robot = AGVRobot(cfg.robot)
        state = robot.reset()
        for _ in range(120):
            for obs in factory.obstacles:
                self.assertFalse(
                    obs.contains_point(state.x, state.y, margin=0.1),
                    f"AGV collided with {obs.name} at ({state.x:.2f}, {state.y:.2f})",
                )
            if state.status == "ARRIVED":
                break
            state = robot.step()
        self.assertEqual(state.status, "ARRIVED")


if __name__ == "__main__":
    unittest.main()
