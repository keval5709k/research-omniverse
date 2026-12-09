"""NVIDIA Sionna 2.x PHY + Ray Tracing (Sionna RT) channel backend.

COMPATIBILITY NOTE:
    Requires NVIDIA Sionna >= 2.0 (PyTorch backend) with `sionna.phy` and
    `sionna.rt` (plus LLVM on macOS/Linux CPU or CUDA on NVIDIA GPUs).
    If `sionna` is not installed in the active Python environment, importing or
    instantiating `SionnaISACChannel` raises `ImportError` explicitly.

This module implements:
1. A procedural Mitsuba-3 XML Smart Factory scene matching `config.FactoryConfig`
   (floor, walls, and static metallic/concrete obstacle boxes).
2. `sionna.rt` ray tracing (`PlanarArray`, `Transmitter`, `Receiver`, `PathSolver`)
   for site-specific LoS/NLoS and multipath Channel Impulse Responses (`paths.cir()`).
3. Conversion from ray-traced CIR to OFDM frequency-domain responses via
   `sionna.phy.channel.cir_to_ofdm_channel` on a `sionna.phy.ofdm.ResourceGrid`.
4. Fallback to `sionna.phy.channel.tr38901.TDL` if `sionna.rt` / Mitsuba is not
   available in a `sionna-no-rt` installation.
"""

import math
import tempfile
from pathlib import Path
import numpy as np

from config import ISACConfig
from isac.channel import (
    BOLTZMANN_K,
    ChannelOutput,
    SPEED_OF_LIGHT,
    TEMP_KELVIN,
    _db_to_linear,
    _dbm_to_watts,
)
from isac.waveform import ISACWaveform
from simulation.factory import SmartFactory
from simulation.robot import RobotState


def _build_factory_mitsuba_xml(factory: SmartFactory) -> str:
    """Generate a minimal Mitsuba 3 XML scene for the Smart Factory floor & obstacles."""
    w, h = factory.width, factory.height
    wall_h = 4.5
    lines = [
        '<scene version="2.1.0">',
        '  <bsdf type="itu-concrete" id="concrete"/>',
        '  <bsdf type="itu-metal" id="metal"/>',
        # Factory floor
        '  <shape type="rectangle" id="floor">',
        '    <transform name="to_world">',
        f'      <scale x="{w / 2:.3f}" y="{h / 2:.3f}" z="1"/>',
        f'      <translate x="{w / 2:.3f}" y="{h / 2:.3f}" z="0"/>',
        "    </transform>",
        '    <ref id="concrete"/>',
        "  </shape>",
        # North & South walls for realistic multipath reflections
        '  <shape type="cube" id="wall_south">',
        '    <transform name="to_world">',
        f'      <scale x="{w / 2:.3f}" y="0.1" z="{wall_h / 2:.3f}"/>',
        f'      <translate x="{w / 2:.3f}" y="-0.1" z="{wall_h / 2:.3f}"/>',
        "    </transform>",
        '    <ref id="concrete"/>',
        "  </shape>",
        '  <shape type="cube" id="wall_north">',
        '    <transform name="to_world">',
        f'      <scale x="{w / 2:.3f}" y="0.1" z="{wall_h / 2:.3f}"/>',
        f'      <translate x="{w / 2:.3f}" y="{h + 0.1:.3f}" z="{wall_h / 2:.3f}"/>',
        "    </transform>",
        '    <ref id="concrete"/>',
        "  </shape>",
    ]

    for obs in factory.obstacles:
        cx, cy = obs.center
        sx = (obs.x_max - obs.x_min) / 2.0
        sy = (obs.y_max - obs.y_min) / 2.0
        sz = obs.height / 2.0
        lines.extend(
            [
                f'  <shape type="cube" id="{obs.name}">',
                '    <transform name="to_world">',
                f'      <scale x="{sx:.3f}" y="{sy:.3f}" z="{sz:.3f}"/>',
                f'      <translate x="{cx:.3f}" y="{cy:.3f}" z="{sz:.3f}"/>',
                "    </transform>",
                '    <ref id="metal"/>',
                "  </shape>",
            ]
        )

    lines.append("</scene>")
    return "\n".join(lines)


class SionnaISACChannel:
    """NVIDIA Sionna 2.x channel backend (Sionna RT + Sionna PHY)."""

    backend_name = "nvidia_sionna"

    def __init__(self, cfg: ISACConfig, factory: SmartFactory):
        import torch
        import sionna.phy
        from sionna.phy.channel import cir_to_ofdm_channel, subcarrier_frequencies
        from sionna.phy.ofdm import ResourceGrid

        self.torch = torch
        self.cfg = cfg
        self.factory = factory
        self.wavelength = SPEED_OF_LIGHT / cfg.carrier_freq
        self.bandwidth_hz = cfg.num_subcarriers * cfg.subcarrier_spacing
        self.noise_power_w = (
            BOLTZMANN_K
            * TEMP_KELVIN
            * self.bandwidth_hz
            * _db_to_linear(cfg.noise_figure_db)
        )

        self.rg = ResourceGrid(
            num_ofdm_symbols=cfg.num_ofdm_symbols,
            fft_size=cfg.num_subcarriers,
            subcarrier_spacing=cfg.subcarrier_spacing,
            num_tx=1,
            num_streams_per_tx=1,
            cyclic_prefix_length=cfg.cp_length,
            pilot_pattern="kronecker",
            pilot_ofdm_symbol_indices=[2, 11],
        )
        self.frequencies = subcarrier_frequencies(
            self.rg.fft_size, self.rg.subcarrier_spacing
        )
        self.cir_to_ofdm_channel = cir_to_ofdm_channel

        # Try loading Sionna RT for deterministic 3D ray tracing
        self.has_rt = False
        try:
            from sionna.rt import (
                PathSolver,
                PlanarArray,
                Receiver,
                Transmitter,
                load_scene,
            )

            self._tmp_dir = tempfile.TemporaryDirectory()
            scene_xml_path = Path(self._tmp_dir.name) / "smart_factory.xml"
            scene_xml_path.write_text(
                _build_factory_mitsuba_xml(factory), encoding="utf-8"
            )

            self.scene = load_scene(str(scene_xml_path))
            self.scene.frequency = cfg.carrier_freq
            self.scene.tx_array = PlanarArray(
                num_rows=1,
                num_cols=1,
                vertical_spacing=0.5,
                horizontal_spacing=0.5,
                pattern="iso",
                polarization="V",
            )
            self.scene.rx_array = PlanarArray(
                num_rows=1,
                num_cols=cfg.num_bs_antennas,
                vertical_spacing=0.5,
                horizontal_spacing=cfg.antenna_spacing_wavelength,
                pattern="iso",
                polarization="V",
            )
            self.bs_rx = Receiver(
                name="bs_rx", position=list(factory.bs_pos_3d)
            )
            self.agv_tx = Transmitter(
                name="agv_tx", position=[3.5, 2.5, 0.8]
            )
            self.scene.add(self.bs_rx)
            self.scene.add(self.agv_tx)
            self.path_solver = PathSolver()
            self.has_rt = True
        except ImportError:
            # sionna-no-rt fallback: stochastic 3GPP TDL channel from sionna.phy
            from sionna.phy.channel.tr38901 import TDL

            self.tdl_los = TDL(
                model="D",
                delay_spread=30e-9,
                carrier_frequency=cfg.carrier_freq,
            )
            self.tdl_nlos = TDL(
                model="A",
                delay_spread=120e-9,
                carrier_frequency=cfg.carrier_freq,
            )

    def simulate_step(
        self,
        robot_state: RobotState,
        tx_waveform: np.ndarray,
        waveform: ISACWaveform,
    ) -> ChannelOutput:
        """Propagate one shared time-domain OFDM waveform via Sionna RT/TDL."""
        expected_samples = self.cfg.num_ofdm_symbols * (
            self.cfg.num_subcarriers + self.cfg.cp_length
        )
        if tx_waveform.shape != (expected_samples,):
            raise ValueError("tx_waveform does not match the configured OFDM frame length")
        tx_grid = waveform.demodulate_time_domain(tx_waveform)
        agv_xy = (robot_state.x, robot_state.y)
        bs_xy = self.factory.bs_xy
        dx = agv_xy[0] - bs_xy[0]
        dy = agv_xy[1] - bs_xy[1]
        dist_2d = max(0.5, math.hypot(dx, dy))
        dist_3d = math.hypot(dist_2d, self.factory.bs_pos_3d[2] - 0.8)
        angle_rad = math.atan2(dy, dx)
        radial_vel = (dx * robot_state.vx + dy * robot_state.vy) / dist_2d
        is_los, blocker = self.factory.check_los(agv_xy)

        if self.has_rt:
            self.agv_tx.position = [robot_state.x, robot_state.y, 0.8]
            paths = self.path_solver(scene=self.scene, max_depth=2, synthetic_array=False)
            a, tau = paths.cir()
            h_ofdm = self.cir_to_ofdm_channel(
                self.frequencies, a, tau, normalize=False
            )
            h_np = h_ofdm.detach().cpu().numpy()
            # Collapse to SISO subcarrier vector for the communication receiver
            h_freq_comm = np.mean(h_np, axis=tuple(range(h_np.ndim - 1)))
            if np.mean(np.abs(h_freq_comm) ** 2) < 1e-18:
                h_freq_comm = np.ones(self.cfg.num_subcarriers, dtype=np.complex128) * 1e-6
        else:
            tdl = self.tdl_los if is_los else self.tdl_nlos
            a, tau = tdl(batch_size=1, num_time_steps=1, sampling_frequency=1.0)
            h_ofdm = self.cir_to_ofdm_channel(self.frequencies, a, tau, normalize=True)
            h_freq_comm = h_ofdm.detach().cpu().numpy().reshape(-1)[: self.cfg.num_subcarriers]

        # Normalize CFR scale and compute SNR from physical path loss
        tx_w = _dbm_to_watts(self.cfg.tx_power_comm_dbm)
        g_lin = _db_to_linear(self.cfg.tx_gain_dbi + self.cfg.rx_gain_dbi)
        fspl_lin = (4.0 * math.pi * dist_3d / self.wavelength) ** 2
        nlos_loss_lin = 1.0 if is_los else _db_to_linear(self.cfg.obstacle_attenuation_db)

        mean_h_pow = max(float(np.mean(np.abs(h_freq_comm) ** 2)), 1e-18)
        h_freq_comm = h_freq_comm / math.sqrt(mean_h_pow)
        rx_power_w = (tx_w * g_lin) / (fspl_lin * nlos_loss_lin)
        comm_snr_lin = max(rx_power_w / self.noise_power_w, 1e-6)
        comm_snr_db = 10.0 * math.log10(comm_snr_lin)
        noise_var_comm = 1.0 / comm_snr_lin

        comm_noise_std = math.sqrt(noise_var_comm / 2.0)
        comm_noise = comm_noise_std * (
            np.random.default_rng(self.cfg.rng_seed + robot_state.step_idx).standard_normal(tx_grid.shape)
            + 1j * np.random.default_rng(self.cfg.rng_seed + 10_000 + robot_state.step_idx).standard_normal(tx_grid.shape)
        )
        comm_rx_waveform = waveform.modulate_time_domain(
            tx_grid * h_freq_comm[None, :] + comm_noise
        )

        # Generate monostatic radar echoes from factory scatterers + moving AGV
        # using the physical radar link budget (same geometry as Sionna scene)
        rng = np.random.default_rng(self.cfg.rng_seed + robot_state.step_idx)
        radar_tx_w = _dbm_to_watts(self.cfg.tx_power_radar_dbm)
        n_ant = self.cfg.num_bs_antennas
        n_sym = self.cfg.num_ofdm_symbols
        noise_std = math.sqrt(self.noise_power_w)

        ant_idx = np.arange(n_ant, dtype=np.float64)[:, None, None]
        sym_idx = np.arange(n_sym, dtype=np.float64)[None, :, None]
        sc_freqs = (np.arange(self.cfg.num_subcarriers) * self.cfg.subcarrier_spacing)[None, None, :]
        echo_grid = np.zeros((n_ant, n_sym, self.cfg.num_subcarriers), dtype=np.complex128)

        def add_scatterer(rng_m: float, ang_rad: float, vr_mps: float, rcs_m2: float, loss_db: float):
            denom = ((4.0 * math.pi) ** 3) * (max(rng_m, 0.5) ** 4) * _db_to_linear(loss_db)
            amp = math.sqrt((radar_tx_w * g_lin * (self.wavelength ** 2) * rcs_m2) / denom) / noise_std
            tau_s = 2.0 * rng_m / SPEED_OF_LIGHT
            fd = 2.0 * vr_mps * self.cfg.carrier_freq / SPEED_OF_LIGHT
            echo_grid[:] += (
                amp
                * np.exp(1j * rng.uniform(0, 2 * math.pi))
                * np.exp(-1j * 2.0 * math.pi * self.cfg.antenna_spacing_wavelength * ant_idx * math.sin(ang_rad))
                * np.exp(1j * 2.0 * math.pi * fd * sym_idx * self.cfg.slot_interval)
                * np.exp(-1j * 2.0 * math.pi * sc_freqs * tau_s)
                * tx_grid[None, :, :]
            )

        for obs in self.factory.get_static_scatterers():
            add_scatterer(obs.range_m, obs.angle_rad, 0.0, obs.rcs_m2, 0.0 if obs.is_los else 16.0)

        add_scatterer(
            dist_2d,
            angle_rad,
            radial_vel,
            2.125,
            0.0 if is_los else 1.5 * self.cfg.obstacle_attenuation_db,
        )

        noise = (rng.standard_normal(echo_grid.shape) + 1j * rng.standard_normal(echo_grid.shape)) / math.sqrt(2.0)
        echo_grid = echo_grid + noise
        radar_echo_waveforms = np.stack(
            [waveform.modulate_time_domain(echo_grid[ant]) for ant in range(n_ant)], axis=0
        )

        return ChannelOutput(
            backend_name=f"{self.backend_name} ({'RT' if self.has_rt else 'TDL'})",
            is_los=is_los,
            blocking_obstacle=blocker,
            true_distance_m=dist_2d,
            comm_snr_db=comm_snr_db,
            noise_var_comm=noise_var_comm,
            comm_rx_waveform=comm_rx_waveform,
            radar_echo_waveforms=radar_echo_waveforms,
            echo_noise_var=1.0,
        )
