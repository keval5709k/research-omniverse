"""Central configuration for the Smart Factory ISAC prototype."""

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class FactoryConfig:
    """2D/3D Smart Factory geometry and static obstacle layout."""

    width: float = 20.0   # meters (X axis)
    height: float = 14.0  # meters (Y axis)
    bs_position: Tuple[float, float, float] = (1.5, 7.0, 3.0)  # (x, y, z) in meters

    # Static obstacles: (name, x_min, y_min, x_max, y_max, height_m, rcs_m2)
    obstacles: List[Tuple[str, float, float, float, float, float, float]] = field(
        default_factory=lambda: [
            ("CNC_Machine_A", 7.2, 4.8, 9.0, 7.8, 2.6, 4.5),
            ("Storage_Rack_B", 11.8, 8.8, 13.8, 10.2, 3.2, 5.0),
            ("Assembly_Cell_C", 12.5, 2.5, 14.5, 4.7, 2.4, 4.0),
        ]
    )


@dataclass
class RobotConfig:
    """Differential-drive AGV configuration and waypoints."""

    start_pos: Tuple[float, float] = (3.8, 6.2)
    goal_pos: Tuple[float, float] = (17.2, 12.8)
    waypoints: List[Tuple[float, float]] = field(
        default_factory=lambda: [
            (3.8, 6.2),
            (6.5, 4.2),    # Approaches south corridor with strong radial velocity (LoS)
            (9.6, 4.3),    # Clears CNC_Machine_A cleanly on south side (LoS)
            (10.6, 6.4),   # Behind CNC_Machine_A relative to BS -> NLoS zone 1
            (11.2, 8.5),   # Re-enters LoS corridor
            (14.4, 8.2),   # Clears Storage_Rack_B on south side (LoS)
            (15.2, 10.6),  # Behind Storage_Rack_B relative to BS -> NLoS zone 2
            (17.2, 12.8),  # Exits NLoS back to LoS at goal
        ]
    )
    nominal_speed: float = 1.4      # m/s
    max_angular_rate: float = 1.6   # rad/s
    dt: float = 0.25                # simulation time step (s)
    agv_height: float = 0.8         # meters
    agv_rcs: float = 2.5            # Radar Cross Section (m^2)


@dataclass
class ISACConfig:
    """Shared OFDM ISAC waveform, channel, sensing, and communication parameters."""

    # RF & OFDM parameters (FR2/6G-like ISAC)
    carrier_freq: float = 28.0e9       # 28 GHz
    subcarrier_spacing: float = 480e3  # 480 kHz -> ~312 m unambiguous range
    num_subcarriers: int = 256         # B = 256 * 480 kHz = 122.88 MHz (range res ~1.22 m)
    cp_length: int = 32
    num_ofdm_symbols: int = 64         # Slow-time slots per coherent processing interval (CPI)
    slot_interval: float = 1.0e-3      # 1 ms between sensing slots -> CPI = 64 ms

    # Shared Time-Frequency Resource Allocation
    # Fraction of subcarriers dedicated to sensing pilots vs communication payload
    sensing_subcarrier_stride: int = 2  # Every 2nd subcarrier = 50% sensing/pilot, 50% comm data
    comm_pilot_stride: int = 8          # Pilot spacing inside comm resource grid for LS eq

    # Antenna Array at Base Station (Uniform Linear Array along Y-axis)
    num_bs_antennas: int = 8
    antenna_spacing_wavelength: float = 0.5  # d = lambda / 2

    # Link Budgets & Noise
    tx_power_comm_dbm: float = 10.0     # AGV uplink Tx power
    tx_power_radar_dbm: float = 10.0    # BS radar Tx power (realistic small-cell indoor 10 mW)
    tx_gain_dbi: float = 4.0
    rx_gain_dbi: float = 4.0
    noise_figure_db: float = 7.0
    obstacle_attenuation_db: float = 15.0  # One-way NLoS shadowing/diffraction loss
    multipath_taps: int = 3

    # Communication Coding & Modulation
    modulation_order: int = 4  # 4 = QPSK (2 bits/symbol)
    use_hamming_fec: bool = True

    # Sensing Estimation Parameters
    range_fft_oversample: int = 16
    angle_fft_size: int = 360
    min_moving_speed_mps: float = 0.25   # Doppler threshold to separate AGV from static clutter
    obstacle_cfar_threshold_db: float = 10.0
    rng_seed: int = 42


@dataclass
class SimulationConfig:
    """Top-level simulation configuration."""

    factory: FactoryConfig = field(default_factory=FactoryConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    isac: ISACConfig = field(default_factory=ISACConfig)
    channel_backend: str = "auto"  # "auto", "local_lightweight", or "nvidia_sionna"
    results_dir: str = "results"
