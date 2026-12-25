<div align="center">

# 🚁 MAYDAY-PFN

**TabPFN-4 flies a damaged Skydio X2 drone through an Arctic snowstorm in MuJoCo — zero neural policy training.**

*Submission for Prior Labs **Advent of TabPFN-4 · Door 17: Give Tabby Limbs***

<a href="https://youtu.be/SSnLBczI3Hw">
  <img src="outputs/mayday_pfn_teaser.gif" alt="MAYDAY-PFN: TabPFN-4 Mid-Air Rotor Fault Compensation in a Snowstorm" width="840">
</a>

**[🎬 Watch the Full 42s Showcase Video on YouTube (`1080p @ 60 FPS`) ↗](https://youtu.be/SSnLBczI3Hw)**

</div>

---

## What Happens

Elf Pine needs a fragile Christmas parcel flown through a worsening snowstorm, using only a laptop full of noisy flight logs—no time to train or hand-tune a new controller when hardware fails.

We fly **three Skydio X2 drones** ([MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)), each carrying a swinging **0.28 kg cable-slung parcel**, through the exact same storm and failures:

| Snowstorm Stage | Physical Challenge | Trained PyTorch MLP | Classical SE(3) PID | **MAYDAY-PFN (`TabPFN-4`)** |
| :--- | :--- | :---: | :---: | :---: |
| **1. Forest Slalom** | Central pine blocks `y = 0`; logs mix Left/Right paths + 30% noisy rookie runs | ❌ **Crashes** (averages modes + noisy logs) | ✅ Clears trees | ✅ **Tracks `BarDistribution` mode** (`output_type="full"`) |
| **2. Rotor #3 Iced (`t = 3.5 s`)** | Front-left rotor loses **58% lift** ($\eta_3 = 0.42$; `13 N` motor ceiling remains) | *(Eliminated)* | ❌ **Crashes** (fixed healthy motor matrix) | ✅ **Adapts in-context in `0.48 s` → `2.4×` throttle (`9.8 N`)** |
| **3. Sensor Freeze (`t = 6.6 s`)** | 5 LiDAR & wind channels drop to raw `np.nan` in peak whiteout | ❌ *(Outputs `NaN`)* | *(Eliminated)* | ✅ **Native `NaN` handling → delivers `< 20 cm` from pad** |

---

## How TabPFN-4 Works in the Control Loop

Two `TabPFN-4` (`v4_default`, `fit_mode="fit_with_cache"`) regressors run inside the flight loop ([`mayday_controller.py`](src/mayday_pfn/controllers/mayday_controller.py)), pooling multi-dimensional outputs into single forward passes ([`tabpfn_backend.py`](src/mayday_pfn/models/tabpfn_backend.py)):

1. **Distributional Navigation (`output_type="full"`, 4,992 bins):**
   Fits on `3,186` raw log rows (`37` numerical, categorical, and `NaN` sensor columns) weighted via TabPFN-4's **`sample_weight`** and **`label_reliability`**. Reads the full posterior to pick the dominant **mode** around symmetric obstacles and the **85th climb quantile** near terrain.
2. **Mid-Air Fault Compensation (Zero Gradient Descent):**
   Learns **inverse body dynamics**: $(\text{upward accel},\; \alpha_{\text{roll}},\; \alpha_{\text{pitch}},\; \alpha_{\text{yaw}}) \to \mathbf{u}_{1..4}$.
   - **Detect (`40 ms`):** When Rotor #3 loses 58% lift, IMU motion lags TabPFN-4's expected thrust by `> 2.0 N`.
   - **Probe (`0.48 s`):** Logs `12` self-supervised `(achieved IMU accel → motor cmd)` rows from onboard sensors while falling.
   - **Adapt:** Appends the post-damage rows with **`sample_weight = 160x..260x`** (setting old healthy rows to `label_reliability = 0.01`) and refreshes the KV cache—immediately boosting Motor #3 hover trim from **`4.1 N → 9.8 N`** (`9.8 × 0.42 ≈ 4.1 N` actual lift).
3. **Fleet Diagnostics (`TabPFN-4` + `group_col`, and `TabPFN-4-Thinking`):**
   [`thinking_audit.py`](src/mayday_pfn/diagnostics/thinking_audit.py) detects hidden rotor wear on held-out turbulent flights (`GroupShuffleSplit` on `flight_id`): **`1.000` ROC-AUC** (`TabPFN-4` with `group_col`) and **`0.985` ROC-AUC** (`TabPFN-4-Thinking`, fitted without `group_col`, so not a like-for-like comparison) vs. **`0.887`** (`RandomForest`).

---

## Story Keyframes

| Intro · Rising Snowfall | Chapter 2 · Rotor #3 Iced (`-58%` Lift) |
| :---: | :---: |
| ![Intro](outputs/keyframes/act1_launch.png) | ![Rotor Strike](outputs/keyframes/act2_bimodal_split.png) |
| **Chapter 4 · Whiteout & 5 Frozen `NaN` Sensors** | **Finale · Compensated Delivery (`2.4×` Throttle)** |
| ![Whiteout NaN](outputs/keyframes/act3_mayday_strike.png) | ![Delivery](outputs/keyframes/act4_nan_delivery.png) |

---

## Quickstart

Requires Python 3.11–3.12 ([`uv`](https://docs.astral.sh/uv/) recommended) and a [Prior Labs API token](https://platform.priorlabs.ai/account/api-keys).

```bash
# 1. Install dependencies
uv sync --python 3.12 --extra dev

# 2. Run the live 3-drone TabPFN-4 mission & Thinking fleet audit (~20s)
export TABPFN_TOKEN="<your-prior-labs-token>"
uv run python scripts/run_mission.py --backend tabpfn4

# 3. Render the 1080p @ 60 FPS video and README teaser GIF (runs 100% offline from saved .npz)
uv run python scripts/render_video.py --fps 60
uv run python scripts/render_teaser_gif.py
```

* **Zero-API offline verification:** `uv run pytest -v` (tests physics, bimodal decoding, baseline failures, and 1080p video rendering locally) or re-run step 3 directly using the included [`outputs/mission_rollout.npz`](outputs/mission_rollout.npz).
* **Optional local GPU mode (`TabPFN-3.5-Fast`):** `uv sync --extra local && HF_TOKEN=... uv run python scripts/run_mission.py --backend local_fast`.

---

## Project Layout

```text
src/mayday_pfn/
├── env/               # MuJoCo winter pine forest MJCF, 200 Hz wind physics, LiDAR, rotor & NaN faults
├── data/              # Noisy multi-branch workshop log generator (sample_weight & label_reliability)
├── models/            # Pooled single-pass TabPFN-4 wrapper & 4,992-bin BarDistribution decoder
├── controllers/       # TabPFN-4 Navigator + Inverse-Dynamics Allocator, PyTorch MLP & SE(3) PID baselines
├── diagnostics/       # Fleet rotor-health benchmark (TabPFN-4 with group_col, Thinking without)
└── viz/               # Steady-cam director, 4-stage 3D blizzard particles & story HUD compositor
```

## License

Apache-2.0 ([`LICENSE`](LICENSE)). Skydio X2 mesh from [MuJoCo Menagerie](assets/skydio_x2/LICENSE).
