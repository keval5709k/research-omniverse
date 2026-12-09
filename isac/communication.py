"""OFDM Communication Link (Telemetry Encoding, QPSK, Hamming FEC, LS Eq, CRC-16)."""

from dataclasses import dataclass
from typing import Dict, Optional
import struct
import numpy as np

from config import ISACConfig
from isac.waveform import ISACWaveform
from simulation.robot import RobotState

STATUS_TO_CODE = {"MOVING": 1, "TURNING": 2, "ARRIVED": 3}
CODE_TO_STATUS = {v: k for k, v in STATUS_TO_CODE.items()}

# Hamming(7, 4) systematic generator & parity-check matrices
_G_HAMMING = np.array(
    [
        [1, 0, 0, 0, 1, 1, 0],
        [0, 1, 0, 0, 1, 0, 1],
        [0, 0, 1, 0, 0, 1, 1],
        [0, 0, 0, 1, 1, 1, 1],
    ],
    dtype=np.uint8,
)
_H_HAMMING = np.array(
    [
        [1, 1, 0, 1, 1, 0, 0],
        [1, 0, 1, 1, 0, 1, 0],
        [0, 1, 1, 1, 0, 0, 1],
    ],
    dtype=np.uint8,
)
# Map 3-bit syndrome tuple -> bit index to flip (None for zero syndrome)
_SYNDROME_TABLE: Dict[tuple, Optional[int]] = {(0, 0, 0): None}
for _col in range(7):
    _SYNDROME_TABLE[tuple(int(x) for x in _H_HAMMING[:, _col])] = _col


@dataclass
class CommResult:
    """Outcome of transmitting one AGV telemetry packet over the shared grid."""

    packet_success: bool
    bit_error_rate: float
    num_tx_bits: int
    num_bit_errors: int
    decoded_payload: Optional[Dict[str, object]]


@dataclass
class SharedOFDMFrame:
    """One transmitted ISAC frame used by both the comm and sensing receivers."""

    tx_info_bits: np.ndarray
    tx_coded_bits: np.ndarray
    tx_grid: np.ndarray
    tx_waveform: np.ndarray


def crc16_ccitt(data: bytes) -> int:
    """Compute standard 16-bit CRC-CCITT over payload bytes."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def encode_telemetry_packet(state: RobotState) -> np.ndarray:
    """Pack AGV state + CRC-16 into a 112-bit binary array."""
    status_code = STATUS_TO_CODE.get(state.status, 0)
    # Quantize coordinates/velocities to mm / mm/s (12 bytes total)
    payload = struct.pack(
        ">HhhhhBB",
        state.step_idx & 0xFFFF,
        int(round(state.x * 1000.0)),
        int(round(state.y * 1000.0)),
        int(round(state.vx * 1000.0)),
        int(round(state.vy * 1000.0)),
        status_code,
        0,
    )
    crc = crc16_ccitt(payload)
    frame_bytes = payload + struct.pack(">H", crc)  # 14 bytes = 112 bits
    bits = np.unpackbits(np.frombuffer(frame_bytes, dtype=np.uint8))
    return bits.astype(np.uint8)


def decode_telemetry_packet(rx_bits: np.ndarray) -> Optional[Dict[str, object]]:
    """Verify CRC-16 and unpack AGV telemetry; returns None on CRC mismatch."""
    if len(rx_bits) < 112:
        return None
    raw_bytes = np.packbits(rx_bits[:112].astype(np.uint8)).tobytes()
    payload = raw_bytes[:12]
    rx_crc = struct.unpack(">H", raw_bytes[12:14])[0]
    if crc16_ccitt(payload) != rx_crc:
        return None
    step_idx, x_mm, y_mm, vx_mm, vy_mm, status_code, _ = struct.unpack(
        ">HhhhhBB", payload
    )
    return {
        "step_idx": int(step_idx),
        "x_m": x_mm / 1000.0,
        "y_m": y_mm / 1000.0,
        "vx_mps": vx_mm / 1000.0,
        "vy_mps": vy_mm / 1000.0,
        "status": CODE_TO_STATUS.get(status_code, "UNKNOWN"),
    }


def hamming74_encode(bits: np.ndarray) -> np.ndarray:
    """Encode a bit vector (length divisible by 4) using Hamming(7,4)."""
    pad = (-len(bits)) % 4
    if pad:
        bits = np.concatenate([bits, np.zeros(pad, dtype=np.uint8)])
    blocks = bits.reshape(-1, 4)
    coded = (blocks @ _G_HAMMING) % 2
    return coded.reshape(-1).astype(np.uint8)


def hamming74_decode(coded_bits: np.ndarray, orig_len: int) -> np.ndarray:
    """Decode Hamming(7,4) bit stream with single-bit error correction."""
    blocks = coded_bits.reshape(-1, 7).copy()
    syndromes = (blocks @ _H_HAMMING.T) % 2
    for i, syn in enumerate(syndromes):
        err_pos = _SYNDROME_TABLE.get((int(syn[0]), int(syn[1]), int(syn[2])))
        if err_pos is not None:
            blocks[i, err_pos] ^= 1
    decoded = blocks[:, :4].reshape(-1)[:orig_len]
    return decoded.astype(np.uint8)


class CommTransceiver:
    """QPSK OFDM transmitter/receiver sharing the ISAC resource grid."""

    def __init__(self, cfg: ISACConfig, waveform: ISACWaveform):
        self.cfg = cfg
        self.waveform = waveform
        self.rng = np.random.default_rng(cfg.rng_seed + 99)

    @staticmethod
    def qpsk_modulate(bits: np.ndarray) -> np.ndarray:
        """Gray-coded unit-energy QPSK modulation."""
        if len(bits) % 2 != 0:
            bits = np.concatenate([bits, np.zeros(1, dtype=np.uint8)])
        pairs = bits.reshape(-1, 2)
        i_ch = 1.0 - 2.0 * pairs[:, 0].astype(np.float64)
        q_ch = 1.0 - 2.0 * pairs[:, 1].astype(np.float64)
        return (i_ch + 1j * q_ch) / np.sqrt(2.0)

    @staticmethod
    def qpsk_demodulate(symbols: np.ndarray) -> np.ndarray:
        """Hard-decision QPSK demapper."""
        b0 = (np.real(symbols) < 0.0).astype(np.uint8)
        b1 = (np.imag(symbols) < 0.0).astype(np.uint8)
        out = np.empty(2 * len(symbols), dtype=np.uint8)
        out[0::2] = b0
        out[1::2] = b1
        return out

    def build_shared_frame(self, robot_state: RobotState) -> SharedOFDMFrame:
        """Create the one physical OFDM waveform transmitted in this ISAC step."""
        tx_info_bits = encode_telemetry_packet(robot_state)
        if self.cfg.use_hamming_fec:
            tx_coded_bits = hamming74_encode(tx_info_bits)
        else:
            tx_coded_bits = tx_info_bits

        tx_syms = self.qpsk_modulate(tx_coded_bits)

        tx_grid = self.waveform.build_resource_grid(tx_syms)
        return SharedOFDMFrame(
            tx_info_bits=tx_info_bits,
            tx_coded_bits=tx_coded_bits,
            tx_grid=tx_grid,
            tx_waveform=self.waveform.modulate_time_domain(tx_grid),
        )

    def receive_shared_frame(
        self, frame: SharedOFDMFrame, rx_waveform: np.ndarray, noise_var_comm: float
    ) -> CommResult:
        """Demodulate and decode the channel output for ``frame.tx_waveform``.

        The channel owns propagation and noise. This receiver only consumes its
        time-domain output; it never creates a separate communication waveform.
        """
        tx_info_bits = frame.tx_info_bits
        tx_coded_bits = frame.tx_coded_bits
        rx_grid = self.waveform.demodulate_time_domain(rx_waveform)

        # Receiver: LS channel estimation on communication pilot subcarriers + linear interp
        pilot_idx = self.waveform.allocation.comm_pilot_subcarriers
        data_idx = self.waveform.allocation.comm_data_subcarriers

        rx_pilots = rx_grid[:, pilot_idx]
        h_est_pilots = np.mean(rx_pilots / self.waveform.comm_pilots, axis=0)

        h_est_real = np.interp(data_idx, pilot_idx, np.real(h_est_pilots))
        h_est_imag = np.interp(data_idx, pilot_idx, np.imag(h_est_pilots))
        h_est_data = h_est_real + 1j * h_est_imag

        # Zero-Forcing / MMSE-regularized single-tap equalization
        rx_data_grid = rx_grid[:, data_idx]
        mmse_denom = (np.abs(h_est_data) ** 2 + noise_var_comm)[None, :]
        eq_data_grid = (rx_data_grid * np.conj(h_est_data)[None, :]) / np.maximum(
            mmse_denom, 1e-12
        )

        rx_data_syms = eq_data_grid.reshape(-1)[: (len(tx_coded_bits) + 1) // 2]
        rx_coded_bits = self.qpsk_demodulate(rx_data_syms)[: len(tx_coded_bits)]

        if self.cfg.use_hamming_fec:
            rx_info_bits = hamming74_decode(rx_coded_bits, len(tx_info_bits))
        else:
            rx_info_bits = rx_coded_bits

        bit_errors = int(np.sum(rx_info_bits != tx_info_bits))
        ber = bit_errors / len(tx_info_bits)
        decoded = decode_telemetry_packet(rx_info_bits)
        packet_ok = decoded is not None and bit_errors == 0

        return CommResult(
            packet_success=packet_ok,
            bit_error_rate=ber,
            num_tx_bits=len(tx_info_bits),
            num_bit_errors=bit_errors,
            decoded_payload=decoded,
        )

    def transmit_and_receive(self, robot_state: RobotState, *args, **kwargs) -> CommResult:
        """Deprecated: propagation now occurs in the shared channel model.

        Kept as an explicit failure so callers cannot silently recreate the old,
        separate communication signal path.
        """
        raise RuntimeError(
            "Build a shared frame, pass frame.tx_waveform to channel.simulate_step(), "
            "then call receive_shared_frame()."
        )
