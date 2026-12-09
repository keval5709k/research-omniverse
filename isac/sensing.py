"""OFDM Radar Sensing Pipeline (Range, Doppler, Angle-of-Arrival, Obstacle Detection).

IMPORTANT:
    This module ONLY processes noisy time-domain radar receive waveforms from
    the shared OFDM transmission, together with known sensing pilots and fixed
    Base Station coordinates `bs_xy`. It NEVER reads ground-truth AGV
    coordinates, distances, or velocities.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import math
import numpy as np

from config import ISACConfig

SPEED_OF_LIGHT = 299_792_458.0


@dataclass
class DetectedObstacle:
    """Static obstacle reflection peak detected from zero-Doppler radar returns."""

    range_m: float
    angle_rad: float
    x: float
    y: float
    peak_snr_db: float


@dataclass
class SensingEstimate:
    """Estimated AGV pose and obstacle reflections from one ISAC echo frame."""

    est_x: float
    est_y: float
    est_range_m: float
    est_angle_rad: float
    est_radial_vel_mps: float
    echo_snr_db: float
    detected_obstacles: List[DetectedObstacle]
    range_angle_map_db: np.ndarray  # Shape (n_angles, n_range_bins_roi)
    range_axis_m: np.ndarray        # Shape (n_range_bins_roi,)
    angle_axis_rad: np.ndarray      # Shape (n_angles,)


class RadarSensingProcessor:
    """2D Range-Doppler + Bartlett ULA AoA estimator for OFDM ISAC echoes."""

    def __init__(
        self,
        cfg: ISACConfig,
        bs_xy: Tuple[float, float],
        max_factory_range_m: float = 28.0,
    ):
        self.cfg = cfg
        self.bs_xy = bs_xy
        self.max_factory_range_m = max_factory_range_m
        self.wavelength = SPEED_OF_LIGHT / cfg.carrier_freq
        self.stride = cfg.sensing_subcarrier_stride

        self.n_sens = len(np.arange(cfg.num_subcarriers)[:: self.stride])
        self.n_r_fft = self.n_sens * cfg.range_fft_oversample
        self.n_d_fft = max(128, cfg.num_ofdm_symbols * 2)

        # Range axis for IFFT bins
        range_res_bin = SPEED_OF_LIGHT / (
            2.0 * self.n_r_fft * self.stride * cfg.subcarrier_spacing
        )
        full_range_axis = np.arange(self.n_r_fft) * range_res_bin
        self.roi_mask = (full_range_axis >= 0.8) & (
            full_range_axis <= self.max_factory_range_m
        )
        self.roi_indices = np.where(self.roi_mask)[0]
        self.range_axis_m = full_range_axis[self.roi_indices]

        # Doppler velocity axis (shifted)
        doppler_freqs = np.fft.fftshift(
            np.fft.fftfreq(self.n_d_fft, d=cfg.slot_interval)
        )
        self.vel_axis_mps = doppler_freqs * self.wavelength / 2.0

        # Precompute Bartlett steering matrix over [-85, +85] deg
        self.angle_axis_rad = np.deg2rad(
            np.linspace(-85.0, 85.0, cfg.angle_fft_size)
        )
        ant_idx = np.arange(cfg.num_bs_antennas, dtype=np.float64)[:, None]
        self.steering_matrix = np.exp(
            -1j
            * 2.0
            * math.pi
            * cfg.antenna_spacing_wavelength
            * ant_idx
            * np.sin(self.angle_axis_rad)[None, :]
        )  # Shape (N_ant, N_angles)

        # Windows to suppress range/Doppler sidelobes (Blackman -> -58 dB sidelobes)
        self.win_r = np.blackman(self.n_sens)[None, None, :]
        self.win_d = np.hanning(cfg.num_ofdm_symbols)[None, :, None]

        # Running static clutter baseline (complex mean across frames for fallback)
        self._static_clutter_rd: Optional[np.ndarray] = None
        self._prev_est_xy: Optional[Tuple[float, float]] = None

    @staticmethod
    def _parabolic_peak(y_vals: np.ndarray, idx: int) -> float:
        """3-point quadratic interpolation around discrete peak `idx`."""
        if idx <= 0 or idx >= len(y_vals) - 1:
            return float(idx)
        y0, y1, y2 = float(y_vals[idx - 1]), float(y_vals[idx]), float(y_vals[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) < 1e-12:
            return float(idx)
        delta = 0.5 * (y0 - y2) / denom
        delta = max(-0.5, min(0.5, delta))
        return float(idx) + delta

    def _estimate_aoa(self, ant_vec: np.ndarray) -> Tuple[float, float]:
        """Estimate AoA (rad) via Bartlett beamformer with parabolic interpolation."""
        spectrum = np.abs(self.steering_matrix.conj().T @ ant_vec) ** 2
        pk = int(np.argmax(spectrum))
        pk_interp = self._parabolic_peak(spectrum, pk)
        ang_step = self.angle_axis_rad[1] - self.angle_axis_rad[0]
        est_ang = float(self.angle_axis_rad[0] + pk_interp * ang_step)
        return est_ang, float(spectrum[pk])

    def _detect_static_obstacles(
        self, rd_cube: np.ndarray, rd_power: np.ndarray, noise_floor: float
    ) -> List[DetectedObstacle]:
        """Detect stationary factory obstacles along the zero-Doppler slice."""
        zero_d_idx = int(np.argmin(np.abs(self.vel_axis_mps)))
        # Combine +/- 1 Doppler bin around 0 m/s
        d_slice = slice(max(0, zero_d_idx - 1), min(self.n_d_fft, zero_d_idx + 2))
        static_profile = np.max(rd_power[:, d_slice], axis=1)

        thresh = noise_floor * (10.0 ** (self.cfg.obstacle_cfar_threshold_db / 10.0))
        detected: List[DetectedObstacle] = []

        # Local peak search with minimum 0.9 m separation
        min_sep_bins = max(
            1,
            int(0.9 / max(self.range_axis_m[1] - self.range_axis_m[0], 1e-3)),
        )
        candidate_peaks = []
        for i in range(1, len(static_profile) - 1):
            if (
                static_profile[i] > thresh
                and static_profile[i] >= static_profile[i - 1]
                and static_profile[i] >= static_profile[i + 1]
            ):
                candidate_peaks.append((float(static_profile[i]), i))

        candidate_peaks.sort(reverse=True)
        chosen_bins: List[int] = []
        for pwr, r_local in candidate_peaks:
            if any(abs(r_local - prev) < min_sep_bins for prev in chosen_bins):
                continue
            chosen_bins.append(r_local)
            r_interp = self._parabolic_peak(static_profile, r_local)
            r_step = self.range_axis_m[1] - self.range_axis_m[0]
            est_r = float(self.range_axis_m[0] + r_interp * r_step)

            ant_vec = rd_cube[:, r_local, zero_d_idx]
            est_ang, _ = self._estimate_aoa(ant_vec)
            ox = self.bs_xy[0] + est_r * math.cos(est_ang)
            oy = self.bs_xy[1] + est_r * math.sin(est_ang)
            snr_db = 10.0 * math.log10(max(pwr / max(noise_floor, 1e-12), 1e-6))
            detected.append(
                DetectedObstacle(
                    range_m=est_r,
                    angle_rad=est_ang,
                    x=ox,
                    y=oy,
                    peak_snr_db=snr_db,
                )
            )
            if len(detected) >= 6:
                break

        return detected

    def estimate(
        self,
        radar_echo_waveforms: np.ndarray,
        sensing_pilots: np.ndarray,
        waveform,
    ) -> SensingEstimate:
        """Estimate pose from echoes of the shared transmitted OFDM waveform."""
        if radar_echo_waveforms.shape[0] != self.cfg.num_bs_antennas:
            raise ValueError("radar_echo_waveforms has the wrong antenna dimension")
        echo_full_grid = np.stack(
            [waveform.demodulate_time_domain(rx) for rx in radar_echo_waveforms], axis=0
        )
        echo_sensing_grid = echo_full_grid[:, :, waveform.allocation.sensing_subcarriers]
        # 1. Pilot matched-filtering: remove known transmitted ZC symbols
        h_echo = echo_sensing_grid * np.conj(sensing_pilots)[None, :, :]
        h_win = h_echo * self.win_r * self.win_d

        # 2. Range IFFT (subcarrier -> delay) & keep factory ROI range bins
        range_cube_full = np.fft.ifft(h_win, n=self.n_r_fft, axis=2) * np.sqrt(
            self.n_r_fft
        )
        range_cube_roi = range_cube_full[:, :, self.roi_indices]  # (N_ant, N_sym, N_roi)

        # 3. Doppler FFT (slow-time -> radial velocity)
        rd_cube = np.fft.fftshift(
            np.fft.fft(range_cube_roi, n=self.n_d_fft, axis=1), axes=1
        ) / np.sqrt(self.cfg.num_ofdm_symbols)
        # Reorder to (N_ant, N_roi, N_d_fft)
        rd_cube = np.transpose(rd_cube, (0, 2, 1))
        rd_power = np.sum(np.abs(rd_cube) ** 2, axis=0)  # (N_roi, N_d_fft)

        noise_floor = float(np.median(rd_power))

        # 4. Detect static obstacles along zero-Doppler slice
        detected_obstacles = self._detect_static_obstacles(
            rd_cube, rd_power, noise_floor
        )

        # 5. Moving target detection via slow-time DC clutter cancellation + Blackman window
        # Subtracting the slow-time mean removes stationary obstacle echoes (f_d = 0)
        # before Doppler FFT so strong static clutter sidelobes cannot mask distant AGVs.
        h_moving = h_echo - np.mean(h_echo, axis=1, keepdims=True)
        win_d_bh = np.blackman(self.cfg.num_ofdm_symbols)[None, :, None]
        range_mov_full = np.fft.ifft(
            h_moving * self.win_r * win_d_bh, n=self.n_r_fft, axis=2
        ) * np.sqrt(self.n_r_fft)
        range_mov_roi = range_mov_full[:, :, self.roi_indices]
        rd_mov_cube = np.fft.fftshift(
            np.fft.fft(range_mov_roi, n=self.n_d_fft, axis=1), axes=1
        ) / np.sqrt(self.cfg.num_ofdm_symbols)
        rd_mov_cube = np.transpose(rd_mov_cube, (0, 2, 1))
        rd_moving = np.sum(np.abs(rd_mov_cube) ** 2, axis=0)

        moving_mask = np.abs(self.vel_axis_mps) >= self.cfg.min_moving_speed_mps
        rd_moving[:, ~moving_mask] = 0.0
        mov_noise_floor = float(np.median(rd_moving[:, moving_mask]))

        peak_flat = int(np.argmax(rd_moving))
        r_idx, d_idx = np.unravel_index(peak_flat, rd_moving.shape)
        peak_power = float(rd_moving[r_idx, d_idx])
        echo_snr_db = 10.0 * math.log10(
            max(peak_power / max(mov_noise_floor, 1e-12), 1e-6)
        )

        # If target stopped (e.g., ARRIVED) and moving SNR is weak, hold last valid estimate
        if echo_snr_db < 7.5 and self._prev_est_xy is not None:
            est_x, est_y = self._prev_est_xy
            est_r = math.hypot(est_x - self.bs_xy[0], est_y - self.bs_xy[1])
            est_ang = math.atan2(est_y - self.bs_xy[1], est_x - self.bs_xy[0])
            est_vr = 0.0
        else:
            # Parabolic refinement in range & Doppler
            r_profile = rd_moving[:, d_idx]
            r_interp = self._parabolic_peak(r_profile, int(r_idx))
            r_step = self.range_axis_m[1] - self.range_axis_m[0]
            est_r = float(self.range_axis_m[0] + r_interp * r_step)

            d_profile = rd_moving[r_idx, :]
            d_interp = self._parabolic_peak(d_profile, int(d_idx))
            d_step = self.vel_axis_mps[1] - self.vel_axis_mps[0]
            est_vr = float(self.vel_axis_mps[0] + d_interp * d_step)

            # Spatial AoA beamforming at the target Range-Doppler bin
            ant_vec = rd_mov_cube[:, r_idx, d_idx]
            est_ang, _ = self._estimate_aoa(ant_vec)

            est_x = self.bs_xy[0] + est_r * math.cos(est_ang)
            est_y = self.bs_xy[1] + est_r * math.sin(est_ang)
            self._prev_est_xy = (est_x, est_y)

        # 6. Compute Range-Angle heatmap at the target Doppler bin for visualization
        ra_complex = self.steering_matrix.conj().T @ rd_mov_cube[:, :, d_idx]
        ra_power = np.abs(ra_complex) ** 2
        ra_db = 10.0 * np.log10(np.maximum(ra_power, 1e-12))

        return SensingEstimate(
            est_x=est_x,
            est_y=est_y,
            est_range_m=est_r,
            est_angle_rad=est_ang,
            est_radial_vel_mps=est_vr,
            echo_snr_db=echo_snr_db,
            detected_obstacles=detected_obstacles,
            range_angle_map_db=ra_db,
            range_axis_m=self.range_axis_m,
            angle_axis_rad=self.angle_axis_rad,
        )
