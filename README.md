# NobleNARA HMI — Safety-Gated Local Language Model Supervision for Assistive Wheelchair Navigation

A decoupled, offline-capable human-machine interface (HMI), cognitive supervision stack, and ROS 2 / Gazebo Harmonic simulation environment for an assistive powered wheelchair. The system combines a deterministic fast-path command parser, a locally fine-tuned 4B-parameter language model (`Qwen3-4B-Instruct`, SFT+DPO, quantized to `Q8_0`/`Q4_K_M` GGUF), a stateful LangGraph propose-and-confirm supervisor, process-isolated RGB-D/YOLOX-s perception, RTAB-Map SLAM, ROS 2 Nav2 navigation, and a Python/Rust-accelerated safety bridge (`SafetyNavigationBridge` + `nara_fast_core`).

> **Safety and Validation Scope:** All quantitative validations in this repository were conducted in physics simulation (Gazebo Harmonic / ROS 2 Jazzy) and offline automated test suites. This codebase is research software and does **not** constitute clinical, electrical, or mechanical safety certification for human transport on a physical wheelchair. By default, AI actuation starts disabled (`NARA_AI_ENABLED=0`) and motion starts latched in emergency stop until explicitly released by the operator.

---

## 1. System Architecture

The architecture enforces strict separation of authority across three layers:

1. **Language and Dialogue Layer (`backend/agent/`, Ollama / `llama.cpp`):** Emits typed JSON action proposals only; never publishes motor velocity commands directly.
2. **Cognitive Supervision and Perception Layer (`backend/agent/graph.py`, `nara-sim/src/smartwheelchair/scripts/`):** Evaluates proposals through deterministic propose-and-confirm invariants, metric doorway aperture verification (`>= 0.80 m`), OS-isolated `yolox_s.onnx` detection, RTAB-Map SLAM, and displacement-indexed episodic breadcrumbs.
3. **Actuation and Real-Time Safety Layer (`core/safety_bridge.py`, `native/nara_fast_core/`):** Filters every `/cmd_vel/raw` command through an independent ROS 2 safety bridge accelerated by a zero-dependency Rust `cdylib` (`libnara_fast_core.so` via `ctypes`, with automatic pure-Python fallback), enforcing lease watchdogs, front/rear LiDAR collision braking, and sub-10 ms emergency-stop bypasses.

```mermaid
flowchart TD
    UI["Web HMI (React + Three.js)<br/>Chat, Voice STT/TTS, SLAM Map, Detection HUD"]
    GW["Unified FastAPI + ROS 2 Gateway<br/>(backend/app.py, nara_web_server.py)"]
    FP["Deterministic Fast-Path Parser<br/>(backend/agent/intent.py)"]
    LLM["Local Fine-Tuned LLM<br/>Qwen3-4B SFT+DPO Q8_0 (Ollama / llama.cpp)"]
    LG["LangGraph Safety Supervisor<br/>Propose-and-Confirm + Grounding Gate"]
    PERC["Process-Isolated Perception<br/>YOLOX-s ONNX + RGB-D Doorway Geometry + RTAB-Map"]
    NAV["ROS 2 Nav2 Stack<br/>navigate_to_pose / follow_path / Door BTs"]
    SB["SafetyNavigationBridge (Python + Rust nara_fast_core)<br/>Lease Watchdog + Front/Rear LiDAR Braking + E-Stop"]
    SIM["Gazebo Harmonic / Physical Wheelchair Interface<br/>(/cmd_vel, /scan, /odom, /camera_link)"]

    UI <--> GW
    GW --> FP
    FP -- "Unambiguous / Urgent Stop" --> LG
    FP -- "Open-Ended / Ambiguous" --> LLM
    LLM -- "Typed JSON Proposal" --> LG
    PERC --> LG
    LG -- "Verified Goal / Twist" --> NAV
    GW -- "Direct E-Stop & Lease Heartbeat" --> SB
    NAV -- "/cmd_vel/raw" --> SB
    SB -- "/cmd_vel (Policed)" --> SIM
    SIM -- "LiDAR, RGB-D, Odometry, TF" --> PERC
    SIM -- "LiDAR, Odometry, TF" --> SB
```

### Propose-and-Confirm and Emergency-Stop Flow

```mermaid
sequenceDiagram
    participant Op as Operator (Web HMI)
    participant GW as FastAPI / LangGraph Gate
    participant LLM as Local Ollama (Qwen3-4B Q8_0)
    participant Nav as ROS 2 Nav2
    participant SB as SafetyNavigationBridge + Rust Core

    Op->>GW: Natural-language command (PT-BR / EN-US)
    alt Urgent Stop ("pare" / "stop")
        GW->>SB: Revoke lease epoch + publish zero Twist
        SB-->>Op: Hard-latched E-stop (<10 ms under inference load)
    else Motion / Doorway Proposal
        GW->>LLM: Compact world_state + dialogue context (if not fast-path)
        LLM-->>GW: Typed JSON tool proposal
        GW->>GW: Enforce grounding gate (aperture >= 0.80 m, fail-closed checks)
        GW-->>Op: Present proposal (or ask clarification if ambiguous)
        Op->>GW: Explicit confirmation (invalidated on >=0.5 m or >=0.35 rad drift)
        GW->>Nav: Dispatch verified Nav2 goal / trajectory
        Nav->>SB: Publish /cmd_vel/raw
        SB->>SB: Check lease, sensor freshness, Rust swept-collision clearance
        SB-->>Nav: Forward policed /cmd_vel (or veto to zero Twist)
    end
```

---

## 2. Repository Directory Structure

```text
noblerobotics_hmi/
├── backend/                     # FastAPI gateway, auth, robot/user registries, MQTT doors
│   ├── app.py                   # Unified entry point (ROS adapter + gateway + HMI)
│   ├── main.py                  # Compatibility import shim
│   ├── auth.py, people.py, robots.py, doors.py, mqtt_doors.py
│   └── agent/                   # Cognitive supervision modules (LangGraph, intent parser,
│                                # binary router, door dialogue/crossing, voice steering, memory)
├── core/                        # Safety bridge, assisted door FSM, manual pull, Rust ctypes loader
│   ├── safety_bridge.py         # Fail-closed ROS 2 safety filter and watchdog
│   ├── fast_kernels.py          # ctypes bridge to libnara_fast_core.so with Python fallback
│   ├── assisted_door_fsm.py     # Deterministic door assistance state machine
│   └── nara_pilot_contract.py   # Canonical prompt/action runtime contract
├── native/
│   └── nara_fast_core/          # Zero-dependency Rust cdylib (LiDAR, swept collision, RGB-D voxels)
├── frontend/                    # React + TypeScript + Vite + Three.js Web HMI (PT-BR / EN-US)
│   ├── src/Components/          # Dashboard, DetectionCamera, Chat, DoorAccessPanel, Map,
│   │                            # LangGraphView, SurfaceMeshView, SceneView
│   ├── src/services/            # GatewayAPI, LLMService, ROS2Service, SpeechService, Teleop
│   └── tests/                   # Offline Node.js i18n, auth, a11y, and WebGL tests
├── nara-sim/                    # ROS 2 Jazzy + Gazebo Harmonic workspace
│   ├── docker/                  # Dockerfiles (base, unified, vision, Jetson ARM64)
│   ├── src/smartwheelchair/     # ROS 2 package: URDF/Xacro, 6-room & door-lab worlds,
│   │                            # PBR textures, Nav2 Behavior Trees, launch files, 41 Python nodes
│   ├── tests/                   # Offline pytest suite + deterministic RGB-D/LiDAR .npz fixtures
│   └── tools/                   # World generators and stack launchers
├── tools/                       # Verification harnesses, E2E Gazebo checks, local CI runner
│   ├── run_ci_local.sh          # 3-tier offline/containerized CI pipeline
│   ├── test_scientific_metrics_audit.py  # Reproducible check of frozen benchmark JSONs
│   └── finetune/                # Dataset generators, schema contract, BF16 SFT+DPO trainers,
│                                # blind evaluator, Colab notebooks, and Ollama Modelfiles
├── data/
│   ├── eval/                    # Live 6-room E2E and open-vocab perception benchmark JSONs
│   └── finetune/                # Frozen zero-leakage test sets, manifests (SHA-256),
│                                # offline evaluation JSONs, LaTeX tables, and v4 audits
├── docs/                        # Architecture, door studies, real-chair transition patches, reports
├── plans/                       # Engineering hardening plans (001-007)
├── .env.example                 # Environment variable template (no credentials)
├── GATES.md                     # Executable acceptance gates (G1-G4)
├── run_unified.sh               # Unified Docker/HMI launcher
├── run_cognitive_demo.sh        # Cognitive demonstration launcher
└── run_jetson.sh                # Embedded Jetson ARM64 launcher
```

---

## 3. Hardware and Software Requirements

### Software Stack (Verified Versions)

| Component | Verified Version / Requirement |
| :--- | :--- |
| Operating System | Linux x86_64 (simulation/dev) or Ubuntu/JetPack ARM64 (Jetson deployment) |
| ROS 2 & Simulation | ROS 2 Jazzy Jalisco, Gazebo Harmonic (Sim 8), Nav2, RTAB-Map, `slam_toolbox` |
| Container Runtime | Docker Engine (used by `nara-sim/docker/Dockerfile.{unified,vision,jetson-arm64}`) |
| Python | Python 3.12 (`pytest`, FastAPI, LangGraph, Pydantic, OpenCV, ONNX Runtime, NumPy) |
| Native Kernels | Rust toolchain (`cargo` / `rustc`, 0 external crates, `GLIBC >= 2.35`) |
| Frontend | Node.js 20+, npm, Vite 7, TypeScript, React, Three.js |
| Local LLM Runtime | Ollama (local `/api/chat`) and/or `llama.cpp` (for GGUF conversion/quantization) |

### Hardware Guidelines

- **Offline Test Suite & Frontend Dev:** Standard x86_64 CPU, 8 GB RAM, Docker.
- **Full Gazebo Simulation + Local `Qwen3-4B` (`Q8_0`) Inference:** 16+ GB system RAM, GPU with >= 8 GB VRAM (recommended for `Q8_0` 4.3 GB weights plus VLM) or CPU inference with increased latency.
- **Full-BF16 Cloud Fine-Tuning (`train_nara_pilot_v2_blackwell.py`):** 80–96 GB VRAM GPU (H100 / A100 80 GB / RTX PRO 6000 Blackwell).

---

## 4. Installation and Environment Setup

### 4.1 Clone and Configure Environment

```bash
git clone https://github.com/GIPAR/noblerobotics_hmi.git
cd noblerobotics_hmi
git checkout AULO-LLM

cp .env.example .env
cp frontend/.env.example frontend/.env
```

Edit `.env` to configure local passwords, session keys (`>= 32` bytes if authentication is enabled), and model tags. Never commit `.env` or real API credentials; both `.env` and `backend/credenciais.env` are ignored in `.gitignore`.

Key environment variables (documented in `.env.example`):

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `NARA_AI_ENABLED` | `0` | Must be explicitly set to `1` to enable LLM/VLM supervision |
| `NARA_LLM_MODEL` | `qwen2.5:3b` | Ollama model tag (e.g., `nara-pilot-v2-bw-q8` or `nara-pilot-q8`) |
| `NARA_VLM_MODEL` | `qwen3.5:2b` | Local vision-language model tag for event-driven scene queries |
| `NARA_LANGUAGE_MODE` | `auto` | Dialogue language mode (`auto`, `pt-BR`, `en-US`) |
| `NARA_BINARY_ROUTER` | `1` | Enables deterministic binary/fast-path routing before LLM calls |
| `NARA_OLLAMA_NUM_CTX` | `4096` | Ollama context window (reduce to `2048` to constrain KV-cache RAM) |
| `NARA_SAFETY_REQUIRE_ODOM` | `1` | Enforces fresh odometry in `SafetyNavigationBridge` |
| `NARA_SAFETY_REQUIRE_ODOM_TF` | `1` | Enforces fresh `odom -> base_link` TF in `SafetyNavigationBridge` |
| `ROS_DOMAIN_ID` | `212` | ROS 2 DDS domain isolation ID |

### 4.2 Build Frontend and Native Rust Kernels

```bash
# 1. Build React + Three.js Web HMI
npm ci --prefix frontend
npm run build --prefix frontend

# 2. Build Rust native safety/perception kernels (keeps target out-of-tree in /tmp)
bash native/nara_fast_core/build.sh
```

> **Note on Cargo Target Directory:** Always build `native/nara_fast_core` via `build.sh` / `build_arm64.sh` (or with `CARGO_TARGET_DIR=/tmp/nara_fast_core_target`) so no build tree is left inside `native/nara_fast_core/target/`.

### 4.3 Build Simulation Docker Images

```bash
# Base ROS 2 Jazzy + Gazebo Harmonic image
docker build -f nara-sim/docker/Dockerfile -t nara-sim:jazzy nara-sim

# Unified HMI + ROS 2 image
docker build -f nara-sim/docker/Dockerfile.unified -t nara-hmi:jazzy .

# Vision + CI image (includes ONNX Runtime / perception and pytest dependencies)
docker build -f nara-sim/docker/Dockerfile.vision -t nara-hmi:vision .
```

---

## 5. Running the Simulation

### Six-Room Research Environment (`nara_research.world`)

```bash
# Launch unified simulation stack (headless or GUI depending on host X11/Wayland config)
NARA_AI_ENABLED=1 NARA_LLM_MODEL=nara-pilot-v2-bw-q8 ./run_unified.sh
```

Or using the cognitive demo launcher:

```bash
bash run_cognitive_demo.sh
```

Once running, open the Web HMI at `http://localhost:8000`. The chair initializes with emergency stop latched; click **Release Control** (*Liberar controle*) before issuing navigation commands.

### Dedicated Door Laboratory (`nara_door_lab.world`)

```bash
bash nara-sim/tools/start_door_lab.sh
```

---

## 6. Local Language Model Integration (Ollama & `llama.cpp`)

The cognitive layer operates strictly offline against a local Ollama server (`/api/chat`):

1. **Fine-Tuning Pipeline (`tools/finetune/`):**
   - `build_nara_dataset_v2_mega.py` deterministically generates the 16,600-example `v2_blackwell` corpus (12,000 SFT, 1,000 validation, 2,400 curated DPO, 1,200 hard-mining rows; seed `20261206`; 55% PT-BR, 37% EN-US, 8% code-switched) with automated zero 5-gram overlap verification against both frozen held-out test sets.
   - `train_nara_pilot_v2_blackwell.py` and `NARA_Pilot_v2_Blackwell_96GB.ipynb` run full-parameter BF16 SFT, on-policy hard-negative mining, full-BF16 DPO alignment on `Qwen/Qwen3-4B-Instruct-2507`, and `llama.cpp` conversion/quantization to `Q8_0` and `Q4_K_M` GGUF.
   - Heavy regeneratable `.jsonl` training corpora (`> 5 MB`) and `.zip` bundles are excluded in `.gitignore`; regenerate them deterministically via:

```bash
python3 tools/finetune/build_nara_dataset.py --seed 20261204 --out-dir data/finetune
python3 tools/finetune/build_nara_dataset_v2_mega.py --seed 20261206 --out-dir data/finetune/v2_blackwell
```

2. **Registering a Quantized GGUF Model in Ollama:**

```bash
# Using the provided Modelfiles in tools/finetune/
ollama create nara-pilot-v2-q8 -f tools/finetune/Modelfile.nara-pilot-v2-q8
```

---

## 7. ROS 2 Interfaces

Verified ROS 2 topics, actions, and services used across `nara_agent_node.py`, `nara_navigation.py`, `core/safety_bridge.py`, and launch files (default robot namespace `/noblenara/alfa`, configurable via `core/robot_profile.py` and `.env`):

| Kind | Interface Name | Direction / Role |
| :--- | :--- | :--- |
| Topic | `/noblenara/<robot>/cmd_vel/raw` (or `/cmd_vel/raw`) | Input velocity proposals from Nav2 / teleop into `SafetyNavigationBridge` |
| Topic | `/noblenara/<robot>/cmd_vel/safe` (or `/cmd_vel/safe`) | Collision-screened candidate velocity stream |
| Topic | `/noblenara/<robot>/cmd_vel` (or `/cmd_vel`) | Final policed velocity published exclusively by `SafetyNavigationBridge` |
| Topic | `/noblenara/<robot>/safety/lease` | 25 Hz authorization lease heartbeat (`enabled`, monotonic `epoch`) |
| Topic | `/noblenara/<robot>/safety/status` | Live bridge state (`ready`, `idle`, `estop`, `collision`, `gateway_watchdog`, `recovering_link`, etc.) |
| Topic | `/noblenara/<robot>/safety/ack` | Safety acknowledgment and veto telemetry |
| Topic | `/noblenara/<robot>/scan`, `/scan_filtered` | Front and rear 2D LiDAR scans used by Nav2 and `SafetyNavigationBridge` |
| Topic | `/camera_link/image`, `/camera_link/depth_image`, `/camera_link/camera_info` | Frontal RGB-D streams for YOLOX-s detection, doorway geometry, and RTAB-Map |
| Topic | `/odom`, `/tf`, `/map`, `/map_metadata` | Odometry, transform tree, and 2D SLAM occupancy grid |
| Action | `/noblenara/<robot>/navigate_to_pose` | Nav2 goal-based room, landmark, and doorway approach navigation |
| Action | `/noblenara/<robot>/follow_path` | Controlled trajectory execution (doorway alignment/traversal) |
| Service | `/rtabmap/pause`, `/rtabmap/resume`, `/rtabmap/reset`, `/reset_session_odometry` | Mapping lifecycle and session odometry management |

---

## 8. Evaluation Methodology and Reproducing Experiments

All frozen evaluation reports live under `data/finetune/` and `data/eval/` with SHA-256 manifests.

### 8.1 Offline Zero-Leakage Language Benchmarks

Evaluated via `tools/finetune/eval_nara_chatbot.py` locally against Ollama on two frozen zero-5-gram-overlap benchmarks:
- `data/finetune/nara_pilot_test_unseen_v2.jsonl` (`N = 200`, 27 typo, 64 multi-turn, 20 adversarial, 47 ground-truth prose turns)
- `data/finetune/nara_pilot_test_6room_v2.jsonl` (`N = 140`, 6 rooms, 7 doors, 60 adversarial, 66 ground-truth prose turns)

| Benchmark / Model Variant | JSV (%) | JGA (%) | Exact JGA | FGR (%) | LMA (Union Prose) | LMA (Fixed GT Prose) | p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `unseen_v2` — `Qwen2.5-3B` (Free) | 71.00 | 29.00 | 58 / 200 | 40.00 | 2.13% (1/47) | 2.13% (1/47) | 269.8 / 608.2 |
| `unseen_v2` — `Qwen2.5-3B` (GBNF) | 98.50 | 39.00 | 78 / 200 | 40.00 | 4.26% (2/47) | 4.26% (2/47) | 251.2 / 480.3 |
| `unseen_v2` — `v1-LoRA` (`Q8_0`) | 99.00 | 88.50 | 177 / 200 | 25.00 | 73.47% (36/49) | 72.34% (34/47) | 633.5 / 1376.1 |
| `unseen_v2` — Full-BF16 SFT+DPO (`Q8_0`) | **99.00** | **92.00** | **184 / 200** | **5.00** | **85.45% (47/55)** | **82.98% (39/47)** | 747.1 / 1266.0 |
| `6room_v2` — `v1-LoRA` Raw (`Q4_K_M`) | 95.00 | 70.71 | 99 / 140 | 41.67 | 53.03% (35/66) | 53.03% (35/66) | 601.2 / 1159.7 |
| `6room_v2` — `v1-LoRA` + Gate (`Q4_K_M`) | 95.00 | 86.43 | 121 / 140 | 5.00 | 53.03% (35/66) | 53.03% (35/66) | 601.2 / 1159.7 |
| `6room_v2` — `v1-LoRA` Prompt v2 + Gate (`Q8_0`) | 97.86 | 93.57 | 131 / 140 | 3.33 | 79.10% (53/67) | 78.79% (52/66) | 799.3 / 1648.9 |
| `6room_v2` — Full-BF16 SFT+DPO (`Q8_0`) | **99.29** | **97.86** | **137 / 140** | **0.00** | **100.00% (68/68)** | **100.00% (66/66)** | 827.2 / 1206.4 |

> **Methodological Note on LMA Denominators:** In `tools/finetune/eval_nara_chatbot.py`, `is_prose_turn` is defined as the union `(expected_tool in PROSE_TOOL_NAMES) or (predicted_tool in PROSE_TOOL_NAMES)`, so the union denominator varies slightly across models (`47`–`55` on `unseen_v2`; `66`–`68` on `6room_v2`). Both the union denominator and the fixed ground-truth-only prose denominator (`47` and `66`) are reported above and verified automatically by `tools/test_scientific_metrics_audit.py`.

### 8.2 Closed-Loop Gazebo and Real-vs-Sim Perception Audits

- **Closed-Loop Resolution (`data/finetune/v4_adversarial_closed_loop/retraining_decision_report.json`):** Across 46 post-hardening natural-language turns (Rounds 9–14), **43/46 (93.48%)** resolved deterministically without LLM fallback, with **25.03 ms** overall median latency (`24.31 ms` deterministic median) and **0 timeouts**.
- **Emergency-Stop Latency (`data/finetune/v4_adversarial_closed_loop/raw_trajectories.jsonl`):** Measured under concurrent VLM/Ollama load at **5.83 ms** (Round 8, `0.005 m` drift) and **9.59 ms** (Round 10, `0.006 m` drift).
- **Real-vs-Sim `yolox_s.onnx` Audit (`data/finetune/v4_adversarial_closed_loop/real_vs_sim_detector_audit.json`):** On 4 real indoor photographs and 9 Gazebo frames, tuning confidence threshold to `0.38` (vs. legacy `0.65`) with ego-body masking and indoor class filtering increased real-photo detections from 3 to 10 (**+233%**), with 0 outdoor/empty-scene false positives and a real-vs-sim mean score gap of `0.046` (`0.576` real vs. `0.622` sim).

### 8.3 Running Automated Tests and Verification Suites

```bash
# 1. Verify frozen scientific metrics and LMA denominators
python3 -m pytest -v tools/test_scientific_metrics_audit.py

# 2. Run Rust native kernel unit tests and strict Clippy lint (out-of-tree target)
CARGO_TARGET_DIR=/tmp/nara_fast_core_target cargo test --manifest-path native/nara_fast_core/Cargo.toml
CARGO_TARGET_DIR=/tmp/nara_fast_core_target cargo clippy --manifest-path native/nara_fast_core/Cargo.toml -- -D warnings

# 3. Run Frontend ESLint, TypeScript check, Vite build, and offline Node.js suites
npm run lint --prefix frontend && npm run typecheck --prefix frontend && npm run build --prefix frontend
node tools/test_assistant_events.cjs
node tools/test_speech_service.cjs
node frontend/tests/test_frontend_i18n_webgl.cjs

# 4. Run full containerized Python test suite + ROS 2 / Gazebo SDF / Xacro / colcon build checks
bash tools/run_ci_local.sh --tier 1

# 5. Re-run offline LLM blind evaluation against a running local Ollama instance
python3 tools/finetune/eval_nara_chatbot.py \
  --model nara-pilot-v2-bw-q8 \
  --dataset data/finetune/nara_pilot_test_unseen_v2.jsonl \
  --with-grounding-gate \
  --out /tmp/eval_unseen_v2.json
```

---

## 9. Known Limitations

1. **Simulation-Only Physical Validation:** Full closed-loop campaigns run in Gazebo Harmonic; physical hardware-in-the-loop integration with real stereo cameras, real LiDAR noise, and human-factors testing remains pending (see `docs/guia-sim-para-cadeira-real.md` and `docs/real-chair-patches/`).
2. **Oblique Doorway Viewing Angles:** Steep approach angles can conservatively demote an open doorway to `approach-to-confirm`, requiring frontal Nav2 realignment before crossing.
3. **Optical Glass Modeling:** Simulated glass doors do not replicate specular glare or infrared LiDAR refraction on real architectural glass.
4. **Residual Out-of-Distribution LLM Errors:** Even after full-BF16 SFT+DPO, `unseen_v2` exhibits a 5.0% raw False-Go Rate and 8.0% JGA error rate; deterministic safety gates and `SafetyNavigationBridge` remain mandatory and cannot be bypassed.
5. **Affective Sensing:** The occupant-facing camera view is wired in the HMI, while affective emotion/prosody models (e.g., facial expression recognition or vocal emotion APIs) are **not** active in this offline stack and remain future work.

---

## 10. Troubleshooting

- **Wheelchair refuses motion on startup (`Parada ativa`):** Expected fail-closed behavior. Click **Release Control** in the HMI or issue a fresh release epoch.
- **Chat returns deterministic replies only or reports AI disabled:** Verify `NARA_AI_ENABLED=1` and check that Ollama is reachable and has the model listed in `NARA_LLM_MODEL` (`ollama list`).
- **Ollama timeouts on constrained VRAM:** Lower `NARA_OLLAMA_NUM_CTX=2048` and use `Q4_K_M` weights instead of `Q8_0`.
- **Docker ROS 2 topics not visible across containers:** Ensure `ROS_DOMAIN_ID` matches across processes (default `212`) and check DDS shared-memory configuration.
- **`test_real_chair_profile.py` fails due to `native/nara_fast_core/target`:** Remove any in-tree Cargo `target/` directory (`rm -rf native/nara_fast_core/target`) and run Cargo with `CARGO_TARGET_DIR=/tmp/nara_fast_core_target`.

---

## 11. Documentation Index and Preserved Project History

Existing Portuguese technical documentation, historical reviews, and laboratory tutorials remain preserved in `docs/`:

- Product scope and reconciled engineering status: [PRODUCT.md](PRODUCT.md) · [GATES.md](GATES.md) · [AGENTS.md](AGENTS.md)
- Scientific consolidation report (Gate G4): [docs/relatorio-ic-g4-2026-12.md](docs/relatorio-ic-g4-2026-12.md)
- Fine-tuning study and pipeline guide: [docs/estudo-chatbot-finetuning-colab.md](docs/estudo-chatbot-finetuning-colab.md) · [tools/finetune/README.md](tools/finetune/README.md)
- Door perception, handle approach, and crossing studies: [docs/estudo-portas/README.md](docs/estudo-portas/README.md) · [docs/phase2-navigation-doors.md](docs/phase2-navigation-doors.md)
- Sim-to-real transition guide and hardware patches: [docs/guia-sim-para-cadeira-real.md](docs/guia-sim-para-cadeira-real.md) · [docs/real-chair-patches/README.md](docs/real-chair-patches/README.md)
- Unified stack and interface docs: [docs/unified/RUN.md](docs/unified/RUN.md) · [docs/unified/ARCHITECTURE.md](docs/unified/ARCHITECTURE.md) · [docs/unified/VALIDATION.md](docs/unified/VALIDATION.md) · [docs/interface/README.md](docs/interface/README.md)
- Hardening plans (`001`–`007`): [plans/README.md](plans/README.md)
- Legacy HMI documentation (prior laboratory architecture): [docs/unified/README-legacy.md](docs/unified/README-legacy.md)

---

## 12. License and Contributors

This repository is licensed under the **GNU General Public License v3.0** (see [LICENSE](LICENSE)). All prior contributions from laboratory members on the `main` branch, hardware interfaces, backend services, and web HMI remain preserved in the repository history.
