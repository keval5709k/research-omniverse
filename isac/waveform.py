"""Shared OFDM ISAC waveform generation and time-frequency resource allocation.

One OFDM grid (num_ofdm_symbols x num_subcarriers) simultaneously carries:
1. Known sensing/reference pilots on comb subcarriers for radar echo processing.
2. Communication pilots (for channel estimation) and modulated telemetry data
   on the remaining subcarriers.
"""

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np

from config import ISACConfig


@dataclass
class ResourceAllocation:
    """Indices and statistics for the shared OFDM ISAC resource grid."""

    num_ofdm_symbols: int
    num_subcarriers: int
    sensing_subcarriers: np.ndarray
    comm_pilot_subcarriers: np.ndarray
    comm_data_subcarriers: np.ndarray
    total_res: int
    sensing_res: int
    comm_pilot_res: int
    comm_data_res: int

    @property
    def sensing_fraction(self) -> float:
        return self.sensing_res / self.total_res

    @property
    def comm_fraction(self) -> float:
        return (self.comm_data_res + self.comm_pilot_res) / self.total_res

    def summary(self) -> Dict[str, float]:
        return {
            "total_res": float(self.total_res),
            "sensing_res": float(self.sensing_res),
            "comm_data_res": float(self.comm_data_res),
            "comm_pilot_res": float(self.comm_pilot_res),
            "sensing_fraction": self.sensing_fraction,
            "comm_fraction": self.comm_fraction,
        }


class ISACWaveform:
    """Generates shared OFDM ISAC frames and performs OFDM mod/demod."""

    def __init__(self, cfg: ISACConfig):
        self.cfg = cfg
        self.allocation = self._build_allocation()
        self._sensing_pilots = self._generate_zadoff_chu_pilots()
        self._comm_pilots = self._generate_comm_pilots()

    def _build_allocation(self) -> ResourceAllocation:
        n_sc = self.cfg.num_subcarriers
        n_sym = self.cfg.num_ofdm_symbols
        all_sc = np.arange(n_sc)

        sensing_sc = all_sc[:: self.cfg.sensing_subcarrier_stride]
        comm_sc = np.setdiff1d(all_sc, sensing_sc)

        comm_pilot_sc = comm_sc[:: self.cfg.comm_pilot_stride]
        comm_data_sc = np.setdiff1d(comm_sc, comm_pilot_sc)

        total_res = n_sym * n_sc
        return ResourceAllocation(
            num_ofdm_symbols=n_sym,
            num_subcarriers=n_sc,
            sensing_subcarriers=sensing_sc,
            comm_pilot_subcarriers=comm_pilot_sc,
            comm_data_subcarriers=comm_data_sc,
            total_res=total_res,
            sensing_res=n_sym * len(sensing_sc),
            comm_pilot_res=n_sym * len(comm_pilot_sc),
            comm_data_res=n_sym * len(comm_data_sc),
        )

    def _generate_zadoff_chu_pilots(self) -> np.ndarray:
        """Constant-amplitude Zadoff-Chu sequence for low-PAPR radar sensing."""
        n_sens = len(self.allocation.sensing_subcarriers)
        n_sym = self.cfg.num_ofdm_symbols
        # Prime length >= n_sens or standard ZC phase over n_sens
        n_idx = np.arange(n_sens)
        u = 7
        base_seq = np.exp(-1j * np.pi * u * n_idx * (n_idx + 1) / max(n_sens, 1))
        # Repeat across slow-time symbols (unit power per RE)
        return np.tile(base_seq[None, :], (n_sym, 1)).astype(np.complex128)

    def _generate_comm_pilots(self) -> np.ndarray:
        """Deterministic QPSK reference symbols for communication LS channel est."""
        rng = np.random.default_rng(12345)
        n_cp = len(self.allocation.comm_pilot_subcarriers)
        n_sym = self.cfg.num_ofdm_symbols
        phases = rng.integers(0, 4, size=(n_sym, n_cp))
        return np.exp(1j * (np.pi / 4.0 + phases * np.pi / 2.0)).astype(np.complex128)

    @property
    def sensing_pilots(self) -> np.ndarray:
        """Shape (num_ofdm_symbols, len(sensing_subcarriers))."""
        return self._sensing_pilots

    @property
    def comm_pilots(self) -> np.ndarray:
        """Shape (num_ofdm_symbols, len(comm_pilot_subcarriers))."""
        return self._comm_pilots

    @property
    def bandwidth_hz(self) -> float:
        return self.cfg.num_subcarriers * self.cfg.subcarrier_spacing

    @property
    def comm_data_capacity_symbols(self) -> int:
        return self.allocation.comm_data_res

    def build_resource_grid(self, comm_data_symbols: np.ndarray) -> np.ndarray:
        """Map sensing pilots, comm pilots, and comm payload onto (M, N_sc) grid."""
        n_sym = self.cfg.num_ofdm_symbols
        n_sc = self.cfg.num_subcarriers
        grid = np.zeros((n_sym, n_sc), dtype=np.complex128)

        # 1. Sensing pilots
        grid[:, self.allocation.sensing_subcarriers] = self._sensing_pilots

        # 2. Communication channel-estimation pilots
        grid[:, self.allocation.comm_pilot_subcarriers] = self._comm_pilots

        # 3. Communication data symbols (pad or truncate to grid capacity)
        cap = self.allocation.comm_data_res
        padded = np.zeros(cap, dtype=np.complex128)
        n_copy = min(len(comm_data_symbols), cap)
        padded[:n_copy] = comm_data_symbols[:n_copy]
        grid[:, self.allocation.comm_data_subcarriers] = padded.reshape(
            n_sym, len(self.allocation.comm_data_subcarriers)
        )
        return grid

    def modulate_time_domain(self, freq_grid: np.ndarray) -> np.ndarray:
        """Apply IFFT and prepend Cyclic Prefix for each OFDM symbol.

        Args:
            freq_grid: Complex array of shape (M, N_sc).
        Returns:
            1D complex baseband time-domain waveform of shape (M * (N_sc + N_cp),).
        """
        n_sc = self.cfg.num_subcarriers
        cp = self.cfg.cp_length
        # Unit-energy IFFT normalization: multiply by sqrt(N_sc)
        time_syms = np.fft.ifft(freq_grid, axis=1) * np.sqrt(n_sc)
        if cp > 0:
            cp_part = time_syms[:, -cp:]
            with_cp = np.concatenate([cp_part, time_syms], axis=1)
        else:
            with_cp = time_syms
        return with_cp.reshape(-1)

    def demodulate_time_domain(self, rx_waveform: np.ndarray) -> np.ndarray:
        """Remove Cyclic Prefix and apply FFT to recover (M, N_sc) grid."""
        n_sym = self.cfg.num_ofdm_symbols
        n_sc = self.cfg.num_subcarriers
        cp = self.cfg.cp_length
        sym_len = n_sc + cp
        blocks = rx_waveform[: n_sym * sym_len].reshape(n_sym, sym_len)
        no_cp = blocks[:, cp:]
        return np.fft.fft(no_cp, axis=1) / np.sqrt(n_sc)
