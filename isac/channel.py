"""Wireless channel models for the Smart Factory ISAC prototype.

Provides:
- `LocalLightweightChannel`: Pure NumPy/SciPy physical-optics & multipath channel
  model runnable on macOS Apple Silicon and any CPU environment. Clearly labeled
  as the lightweight local substitute when NVIDIA Sionna is unavailable.
- `get_channel_model(...)`: Selects either `nvidia_sionna` (in `isac/sionna_backend.py`)
  or `local_lightweight` without silent mislabeling.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import math
import numpy as np

from config import ISACConfig
from isac.waveform import ISACWaveform
from simulation.factory import SmartFactory
from simulation.robot import RobotState

SPEED_OF_LIGHT = 299_792_458.0
BOLTZMANN_K = 1.380649e-23
TEMP_KELVIN = 290.0


@dataclass
class ChannelOutput:
    """Simulated physical channel outputs for one ISAC frame.

    Note: The sensing receiver MUST only inspect `radar_echo_waveforms` (and
    NOT `true_distance_m` or `true_los`), which are recorded strictly for metrics.
    """

    backend_name: str
    is_los: bool
    blocking_obstacle: Optional[str]
    true_distance_m: float
    comm_snr_db: float
    noise_var_comm: float
    comm_rx_waveform: np.ndarray  # Channel output for the shared transmitted waveform
    radar_echo_waveforms: np.ndarray # Shape (num_bs_antennas, frame_samples)
    echo_noise_var: float


def _db_to_linear(db: float) -> float:
    return 10.0 ** (db / 10.0)


def _dbm_to_watts(dbm: float) -> float:
    return 10.0 ** ((dbm - 30.0) / 10.0)


class LocalLightweightChannel:
    """Lightweight physics-based LoS/NLoS multipath + radar echo channel (CPU).

    Models:
    - Free-space path loss (Friis) at `carrier_freq`
    - Geometric LoS vs obstacle-blocked NLoS shadowing (`obstacle_attenuation_db`)
    - Multipath frequency-selective channel impulse response (direct + wall bounce
      + scattered NLoS taps)
    - Monostatic radar echo tensor at the BS ULA including:
      * Moving AGV echo (2-way range delay, Doppler shift, ULA angle steering)
      * Static factory obstacle echoes (zero Doppler, range, angle, obstacle RCS)
      * Optional wall-bounce ghost echo when NLoS occurs
      * Complex AWGN thermal noise
    """

    backend_name = "local_lightweight"

    def __init__(self, cfg: ISACConfig, factory: SmartFactory):
        self.cfg = cfg
        self.factory = factory
        self.rng = np.random.default_rng(cfg.rng_seed)
        self.wavelength = SPEED_OF_LIGHT / cfg.carrier_freq
        self.bandwidth_hz = cfg.num_subcarriers * cfg.subcarrier_spacing
        # Thermal noise power: N = k_B * T * B * NF
        self.noise_power_w = (
            BOLTZMANN_K
            * TEMP_KELVIN
            * self.bandwidth_hz
            * _db_to_linear(cfg.noise_figure_db)
        )

    def simulate_step(
        self,
        robot_state: RobotState,
        tx_waveform: np.ndarray,
        waveform: ISACWaveform,
    ) -> ChannelOutput:
        """Propagate one shared time-domain OFDM transmission to both receivers."""
        expected_samples = self.cfg.num_ofdm_symbols * (
            self.cfg.num_subcarriers + self.cfg.cp_length
        )
        if tx_waveform.shape != (expected_samples,):
            raise ValueError("tx_waveform does not match the configured OFDM frame length")
        # Demodulating the actual samples keeps all later propagation tied to this
        # one emission (rather than recreating separate sensing/comm grids).
        tx_grid = waveform.demodulate_time_domain(tx_waveform)
        sensing_subcarriers = waveform.allocation.sensing_subcarriers
        agv_xy = (robot_state.x, robot_state.y)
        bs_xy = self.factory.bs_xy
        dx = agv_xy[0] - bs_xy[0]
        dy = agv_xy[1] - bs_xy[1]
        dz = self.factory.bs_pos_3d[2] - 0.8
        dist_2d = max(0.5, math.hypot(dx, dy))
        dist_3d = math.hypot(dist_2d, dz)
        angle_rad = math.atan2(dy, dx)

        # Radial velocity away from BS
        radial_vel = (dx * robot_state.vx + dy * robot_state.vy) / dist_2d

        is_los, blocker = self.factory.check_los(agv_xy)

        # ------------------------------------------------------------------
        # 1. Communication Link Channel (AGV -> Base Station)
        # ------------------------------------------------------------------
        tx_w = _dbm_to_watts(self.cfg.tx_power_comm_dbm)
        g_lin = _db_to_linear(self.cfg.tx_gain_dbi + self.cfg.rx_gain_dbi)
        fspl_lin = (4.0 * math.pi * dist_3d / self.wavelength) ** 2
        nlos_loss_lin = (
            1.0 if is_los else _db_to_linear(self.cfg.obstacle_attenuation_db)
        )

        # Multipath taps: [direct/diffracted path, wall bounce, random scatter]
        wall_bounce = self.factory.get_wall_bounce_point(agv_xy)
        d_wall = wall_bounce[2] if wall_bounce is not None else dist_3d * 1.35

        tap_delays = [dist_3d / SPEED_OF_LIGHT, d_wall / SPEED_OF_LIGHT]
        # Direct/diffracted tap power + weaker multipath taps
        if is_los:
            p_direct = 1.0
            p_wall = 0.08
            p_scat = 0.04
        else:
            p_direct = 0.55
            p_wall = 0.30
            p_scat = 0.15

        tap_delays.append((dist_3d + 2.2) / SPEED_OF_LIGHT)
        raw_powers = np.array([p_direct, p_wall, p_scat], dtype=np.float64)
        raw_powers /= np.sum(raw_powers)

        # Random small-scale phase/fading per tap (Rician in LoS, Rayleigh-like in NLoS)
        phases = self.rng.uniform(0.0, 2.0 * math.pi, size=3)
        if is_los:
            fading = np.array(
                [
                    0.92 + 0.08 * (self.rng.standard_normal() + 1j * self.rng.standard_normal()) / math.sqrt(2),
                    (self.rng.standard_normal() + 1j * self.rng.standard_normal()) / math.sqrt(2),
                    (self.rng.standard_normal() + 1j * self.rng.standard_normal()) / math.sqrt(2),
                ]
            )
        else:
            fading = (
                self.rng.standard_normal(3) + 1j * self.rng.standard_normal(3)
            ) / math.sqrt(2.0)

        tap_gains = np.sqrt(raw_powers) * np.exp(1j * phases) * fading
        # Normalize channel energy around expected path gain
        rx_power_w = (tx_w * g_lin) / (fspl_lin * nlos_loss_lin)
        # Scale normalized channel so average |H|^2 = 1 and noise variance reflects 1/SNR
        tap_gains = tap_gains / max(math.sqrt(np.mean(np.abs(tap_gains) ** 2)), 1e-6)
        # Preserve small-scale fading amplitude variations across frames
        channel_inst_power = float(np.sum(np.abs(tap_gains) ** 2) / len(tap_gains))

        k_idx = np.arange(self.cfg.num_subcarriers, dtype=np.float64)
        sc_freqs = k_idx * self.cfg.subcarrier_spacing
        h_freq_comm = np.zeros(self.cfg.num_subcarriers, dtype=np.complex128)
        for gain, tau in zip(tap_gains, tap_delays):
            h_freq_comm += gain * np.exp(-1j * 2.0 * math.pi * sc_freqs * tau)
        # Normalize mean power of H across subcarriers to ~fading_gain
        h_freq_comm /= math.sqrt(3.0)

        instant_rx_w = rx_power_w * float(np.mean(np.abs(h_freq_comm) ** 2))
        comm_snr_lin = max(instant_rx_w / self.noise_power_w, 1e-6)
        comm_snr_db = 10.0 * math.log10(comm_snr_lin)
        # In normalized symbol domain (E[|x|^2] = 1), noise variance relative to mean signal=1:
        noise_var_comm = float(np.mean(np.abs(h_freq_comm) ** 2)) / comm_snr_lin

        # Apply the common one-way multipath channel to the shared OFDM frame.
        noise_std_comm = np.sqrt(max(noise_var_comm, 1e-12) / 2.0)
        comm_noise = noise_std_comm * (
            self.rng.standard_normal(tx_grid.shape) + 1j * self.rng.standard_normal(tx_grid.shape)
        )
        comm_rx_waveform = waveform.modulate_time_domain(
            tx_grid * h_freq_comm[None, :] + comm_noise
        )

        # ------------------------------------------------------------------
        # 2. Monostatic radar echoes of that same transmitted OFDM frame
        # ------------------------------------------------------------------
        radar_tx_w = _dbm_to_watts(self.cfg.tx_power_radar_dbm)
        n_ant = self.cfg.num_bs_antennas
        n_sym = self.cfg.num_ofdm_symbols

        ant_idx = np.arange(n_ant, dtype=np.float64)[:, None, None]
        sym_idx = np.arange(n_sym, dtype=np.float64)[None, :, None]
        sc_freqs = (np.arange(self.cfg.num_subcarriers) * self.cfg.subcarrier_spacing)[None, None, :]

        # Normalize echoes by noise standard deviation so signal amplitudes are well-conditioned
        noise_std = math.sqrt(self.noise_power_w)
        echo_grid = np.zeros((n_ant, n_sym, self.cfg.num_subcarriers), dtype=np.complex128)

        def add_echo(
            rng_m: float,
            ang_rad: float,
            vr_mps: float,
            rcs_m2: float,
            extra_loss_db: float = 0.0,
        ) -> None:
            # Radar range equation: P_echo = P_tx * G^2 * lambda^2 * sigma / ((4*pi)^3 * R^4 * L)
            denom = ((4.0 * math.pi) ** 3) * (max(rng_m, 0.5) ** 4) * _db_to_linear(extra_loss_db)
            p_echo = (radar_tx_w * g_lin * (self.wavelength ** 2) * rcs_m2) / denom
            amp = math.sqrt(p_echo) / noise_std
            phase0 = self.rng.uniform(0.0, 2.0 * math.pi)

            tau = 2.0 * rng_m / SPEED_OF_LIGHT
            f_doppler = 2.0 * vr_mps * self.cfg.carrier_freq / SPEED_OF_LIGHT
            d_spacing = self.cfg.antenna_spacing_wavelength  # in wavelengths

            delay_term = np.exp(-1j * 2.0 * math.pi * sc_freqs * tau)
            doppler_term = np.exp(1j * 2.0 * math.pi * f_doppler * sym_idx * self.cfg.slot_interval)
            aoa_term = np.exp(-1j * 2.0 * math.pi * d_spacing * ant_idx * math.sin(ang_rad))

            echo_grid[:] += (
                amp
                * np.exp(1j * phase0)
                * aoa_term
                * doppler_term
                * delay_term
                * tx_grid[None, :, :]
            )

        # (a) Static factory obstacle echoes (0 m/s radial velocity)
        for obs in self.factory.get_static_scatterers():
            obs_loss = 0.0 if obs.is_los else 16.0
            add_echo(
                rng_m=obs.range_m,
                ang_rad=obs.angle_rad,
                vr_mps=0.0,
                rcs_m2=obs.rcs_m2,
                extra_loss_db=obs_loss,
            )

        # (b) Moving AGV echo (subject to two-way NLoS loss if blocked by obstacle)
        # Note: Two-way NLoS attenuation degrades echo SNR and increases estimation error.
        agv_two_way_loss = 0.0 if is_los else (1.5 * self.cfg.obstacle_attenuation_db)
        add_echo(
            rng_m=dist_2d,
            ang_rad=angle_rad,
            vr_mps=radial_vel,
            rcs_m2=0.85 * 2.5,
            extra_loss_db=agv_two_way_loss,
        )

        # (c) When NLoS occurs, add a weaker diffracted/wall-bounced multipath AGV echo
        if not is_los and wall_bounce is not None:
            bx, by, d_one_way = wall_bounce
            bounce_ang = math.atan2(by - bs_xy[1], bx - bs_xy[0])
            add_echo(
                rng_m=d_one_way,
                ang_rad=bounce_ang,
                vr_mps=0.85 * radial_vel,
                rcs_m2=0.45,
                extra_loss_db=16.0,
            )

        # Add normalized complex circular Gaussian thermal noise (variance = 1.0)
        noise = (
            self.rng.standard_normal(echo_grid.shape)
            + 1j * self.rng.standard_normal(echo_grid.shape)
        ) / math.sqrt(2.0)
        echo_grid = echo_grid + noise
        radar_echo_waveforms = np.stack(
            [waveform.modulate_time_domain(echo_grid[ant]) for ant in range(n_ant)], axis=0
        )

        return ChannelOutput(
            backend_name=self.backend_name,
            is_los=is_los,
            blocking_obstacle=blocker,
            true_distance_m=dist_2d,
            comm_snr_db=comm_snr_db,
            noise_var_comm=noise_var_comm,
            comm_rx_waveform=comm_rx_waveform,
            radar_echo_waveforms=radar_echo_waveforms,
            echo_noise_var=1.0,
        )


def get_channel_model(
    backend: str, cfg: ISACConfig, factory: SmartFactory
):
    """Instantiate the requested channel backend honestly without silent fallback."""
    if backend == "local_lightweight":
        return LocalLightweightChannel(cfg, factory)

    if backend == "nvidia_sionna":
        from isac.sionna_backend import SionnaISACChannel

        return SionnaISACChannel(cfg, factory)

    if backend == "auto":
        try:
            from isac.sionna_backend import SionnaISACChannel

            return SionnaISACChannel(cfg, factory)
        except ImportError:
            return LocalLightweightChannel(cfg, factory)

    raise ValueError(
        f"Unknown channel_backend '{backend}'. "
        "Choose 'auto', 'local_lightweight', or 'nvidia_sionna'."
    )
