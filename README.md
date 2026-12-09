# Smart Factory Integrated Sensing and Communication (ISAC) Prototype

A basic, mathematically grounded research prototype demonstrating **Integrated Sensing and Communication (ISAC)** for a Smart Factory using a shared 6G OFDM waveform, with separated **NVIDIA Isaac Sim** and **NVIDIA Sionna** integrations plus a clearly labeled local CPU simulation for Apple Silicon / non-RTX development machines.

---

## 1. Environment & Hardware Compatibility Summary

| Component | Local macOS Apple Silicon (`arm64`) | NVIDIA Linux / RTX Workstation |
|---|---|---|
| **Core ISAC Signal Processing (`isac/waveform.py`, `sensing.py`, `communication.py`)** | Supported (NumPy / SciPy) | Supported |
| **Lightweight Factory & Channel (`simulation/factory.py`, `isac/channel.py`)** | Supported (CPU substitute) | Supported |
| **NVIDIA Sionna (`isac/sionna_backend.py`)** | Partial (`sionna>=2.0` needs Python 3.11–3.12 + PyTorch + LLVM for `sionna-rt`; CPU/MPS only, no CUDA) | Full GPU/CUDA acceleration (`sionna.phy` + `sionna.rt`) |
| **NVIDIA Isaac Sim (`simulation/isaac_sim_app.py`)** | **Not Supported** (requires Ubuntu 22.04/24.04 x64 or Windows 11 + NVIDIA RTX GPU $\ge 16\,\text{GB}$ VRAM) | Full 3D RTX physics, `WheeledRobot`, & RTX LiDAR |

> **Important:** On macOS, `main.py` (`--backend auto`) runs the `local_lightweight` channel and `simulation/factory.py` kinematics so every signal-processing calculation runs genuinely on real complex baseband waveforms without pretending Isaac Sim or GPU Sionna is executing. Passing `--backend nvidia_sionna` fails explicitly if `sionna` is not installed.

---

## 2. Project Structure

```text
research/
├── README.md
├── requirements.txt
├── config.py                     # Factory, AGV, and shared OFDM ISAC parameters
├── main.py                       # End-to-end simulation coordinator & CLI
├── simulation/
│   ├── factory.py                # Local 2D/3D factory geometry & LoS/NLoS ray checks
│   ├── robot.py                  # Differential-drive AGV kinematics
│   └── isaac_sim_app.py          # Standalone NVIDIA Isaac Sim (RTX) factory + AGV app
├── isac/
│   ├── waveform.py               # Shared OFDM resource grid, ZC pilots, IFFT/FFT + CP
│   ├── channel.py                # Local physics-based multipath + radar echo channel
│   ├── sionna_backend.py         # NVIDIA Sionna 2.x (sionna.phy + sionna.rt) backend
│   ├── sensing.py                # 2D Range-Doppler FFT + Bartlett AoA estimator
│   └── communication.py          # Telemetry packing, CRC-16, Hamming(7,4), QPSK, LS eq
├── visualization/
│   └── plots.py                  # Trajectory, SNR, error, Range-Angle, and GIF plots
├── tests/
│   └── test_isac.py              # Unit & integration verification tests
└── results/                      # Generated CSV, JSON summary, PNG plots, and GIF
```

---

## 3. Architecture & Signal Processing Concepts

### 3.1 Shared OFDM Resource Allocation (`isac/waveform.py`)
A single OFDM frame of $M = 64$ slow-time slots and $N_{\text{sc}} = 256$ subcarriers ($f_c = 28\,\text{GHz}$, $\Delta f = 480\,\text{kHz}$, $B = 122.88\,\text{MHz}$) is partitioned into:
- **50% Sensing Resource Elements (REs):** Comb subcarriers carrying unit-magnitude Zadoff–Chu reference symbols across all $M$ slots.
- **50% Communication REs:** Remaining subcarriers divided into LS channel-estimation pilots (`comm_pilot_stride=8`) and QPSK payload symbols carrying AGV telemetry.

For every simulation step, this grid is IFFT/CP modulated **once** into one
time-domain waveform. That exact sample vector is the only input to the channel
model. The channel returns a communications receive waveform and one radar echo
waveform per BS antenna; both receiver pipelines FFT those returned samples.
There is no separate pilot-only sensing transmission or separate communication
grid/channel application.

### 3.2 Wireless Channel & Radar Echo Model (`isac/channel.py` / `isac/sionna_backend.py`)
- **Shared propagation model:** The common transmitted OFDM waveform is passed through the same factory geometry, LoS/NLoS decision, path loss, multipath response, and thermal-noise model for the communications receive waveform and the monostatic radar echoes.
- **Radar Sensing Echoes (Monostatic at BS 8-element ULA):**
  $$Y_{\text{echo}}[a, m, k] = \sum_{q} \alpha_q \, e^{-j 2\pi \Delta f k \tau_q} \, e^{j 2\pi f_{d,q} m T_{\text{slot}}} \, e^{-j 2\pi d_\lambda a \sin\theta_q} \, X_{\text{sens}}[m, k] + w[a, m, k]$$
  where $\tau_q = 2R_q / c$, $f_{d,q} = 2 v_{r,q} f_c / c$, and $\alpha_q$ follows the two-way radar range equation with NLoS attenuation when blocked.

### 3.3 Independent Radar Sensing (`isac/sensing.py`)
The sensing receiver **never sees ground-truth AGV coordinates**:
1. **Pilot Matched Filtering:** Multiply $Y_{\text{echo}}$ by $X_{\text{sens}}^*$.
2. **Range–Doppler Processing:** Zero-padded Range IFFT (subcarrier axis) + Doppler FFT (slow-time axis).
3. **Static Obstacle Detection:** Peaks along the zero-Doppler slice ($|v_r| < 0.25\,\text{m/s}$) detect static factory machinery/racks.
4. **Moving AGV Extraction & AoA:** Mask zero-Doppler clutter, pick the moving peak with parabolic sub-bin interpolation for $\hat{R}$, and apply **Bartlett spatial beamforming** across the 8 BS antennas to estimate $\hat{\theta}$ and $(\hat{x}, \hat{y}) = (x_{\text{BS}} + \hat{R}\cos\hat{\theta},\; y_{\text{BS}} + \hat{R}\sin\hat{\theta})$.

### 3.4 Communication Pipeline (`isac/communication.py`)
- Packs `(step_idx, x, y, vx, vy, status)` + **16-bit CRC-CCITT** into 112 bits.
- Encodes with **Hamming(7,4) FEC**, modulates with Gray-coded **QPSK**, equalizes via LS pilot interpolation + MMSE weighting, decodes, and verifies CRC-16 to measure **BER** and **Packet Success Rate**.

---

## 4. Running Locally (macOS / CPU)

```bash
# 1. Install local dependencies (already present if numpy/scipy/matplotlib/pillow are installed)
pip install -r requirements.txt

# 2. Run verification tests
python3 -m unittest discover -s tests -v

# 3. Run the ISAC simulation and generate plots + GIF in results/
python3 main.py --backend local_lightweight

# 4. Or launch the live interactive visualization dashboard window while running
python3 main.py --live
```

Generated outputs in `results/`:
- `actual_vs_estimated_position.png`
- `snr_vs_distance.png`
- `position_error_over_time.png`
- `sensing_range_angle_map.png`
- `isac_factory_animation.gif`
- `simulation_metrics.csv` and `summary.json`

---

## 5. Running with Actual NVIDIA Isaac Sim & NVIDIA Sionna

### A. NVIDIA Sionna (2.x) on Linux/RTX (or macOS Python 3.11/3.12 with LLVM)
1. Create a Python 3.11 or 3.12 virtual environment and install PyTorch ($\ge 2.9$) + Sionna ($\ge 2.0$):
   ```bash
   python3.11 -m venv .venv_sionna
   source .venv_sionna/bin/activate
   pip install torch>=2.9.0 sionna>=2.0.0 numpy scipy matplotlib pillow
   ```
   *(On macOS, `brew install llvm` is required for `sionna-rt` / Mitsuba 3 CPU/Metal ray tracing.)*
2. Run the prototype using the real NVIDIA Sionna backend:
   ```bash
   python main.py --backend nvidia_sionna
   ```

### B. NVIDIA Isaac Sim (Ubuntu 22.04/24.04 x64 or Windows 11 with RTX GPU $\ge 16\,\text{GB}$ VRAM)
1. Install **NVIDIA Isaac Sim 5.x or 6.x** (requires RTX GPU with RT cores).
2. Run the Omniverse factory and its normal waypoint-following AGV using Isaac Sim's bundled Python launcher:
   ```bash
   /path/to/isaac-sim/python.sh simulation/isaac_sim_app.py
   ```
   Add `--gui` to view the simulation and `--max-steps 300` to change its length.

   This creates the 20 m × 14 m factory, its boundary walls, the obstacles from
   `config.py`, a base station, and a Jetbot-based AGV. The AGV follows the
   configured waypoints using a differential-drive controller and has RTX LiDAR.
   It logs `results/isaac_sim_trajectory.json`, ready to connect to the ISAC
   channel. This Omniverse stage is the first implementation layer; ray-traced
   radio propagation and LLM task planning can be added on top later.
