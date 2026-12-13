<h1 align="center">🧬 Genesis-X</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Dependencies-ZERO-success?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Tests-93_passing-brightgreen?style=for-the-badge&logo=githubactions&logoColor=white" />
  <img src="https://img.shields.io/badge/Reproducible-Per_Seed-purple?style=for-the-badge" />
</p>

<p align="center">
  <b>⚡ A digital organism that learns to survive unseen worlds — train it, shock it with lightning, drown it in lava, and watch its heartbeat on a live terminal ECG.</b>
</p>

---

## 📖 Overview

Genesis-X is a **reproducible numeric adaptation experiment**: a small organism with an
online feature-based prediction model is dropped into hostile hidden-target worlds and must
adapt using nothing but its own observations. It never sees the reward, never sees the
hidden target, and never cheats — every adaptation is earned.

The project is a full research sandbox in pure **standard-library Python**:

- **Challenge worlds** — hidden targets that drift, storm, pulse, and explode; extensible
  with your own Python scripts (electric fences, lightning strikes, lava pools, sky drops…).
- **Place** — 3D digital worlds with regions, physics impulses, boundary walls, and flooded
  media that distort the organism's senses.
- **Challenge-EC lab** — an interactive control room where *you* play the weather: strike,
  bolt, dunk, and fly the organism on demand, with a **realtime terminal dashboard** drawing
  its reward heartbeat in braille.
- **Training & benchmarks** — declared training scenarios, frozen held-out exams, and a
  persistent model memory so Genesis stays educated between sessions.

## ✨ Key Features

### 🧠 Honest Adaptation
- Feature-based online learner with a power-of-two feature basis
- Gated model memory: learns *what* to remember, and audits itself
- The organism **never** receives evaluator targets, rewards, or hidden state
- Deterministic per seed — identical seeds produce identical transcripts, forever

### 🌋 User-Authorable Challenge Worlds
- Built-in families: dynamic, periodic, regime-shift, pulse, storms, chaotic…
- Drop a Python script in `examples/`, register it, and it joins the roster
- Ship experiments as data: `CHALLENGE_CONFIG`, `CHALLENGE_COMMANDS`, `CHALLENGE_BENCHMARK`
- Shipped examples: **electric_fence** (accumulating charge), **lightning_strike**
  (one-step bolts, self-healing sky), **lava_pool** (four real-world lava types, thermal
  mass), **sky_drop** (fly *n* meters, drop at *n* km/h)

### 🎮 Challenge-EC Lab & Realtime Dashboard
- Interactive REPL *or* live TUI dashboard (auto-stepping world, pause/resume/tempo)
- **Braille ECG reward trace** — Genesis's heartbeat drawn like a heart monitor
- **Impact monitor** — every sudden reward drop is explained in the log
- **Welfare monitor** — ⚠ warns when the genome is torn or collapsed by out-of-scale shocks
- Chained commands: `tempo 40 ; bolt 5 4 8 ; dunk 1 1200 0.5 5` in one line
- Command history with ↑/↓ arrows

### 🌍 Place — 3D Digital Worlds
- Composite regions with a 6-feature observation vector `(x, y, z, intensity, volatility, signal)`
- Physics: impulses with linear decay and boundary-sphere walls
- Flooded media: damping, lag, and volatility scaling — digital "gills" measured by weight shift

### 🎓 Training That Sticks
- `--train-until-benchmark`: declared training scenarios → frozen held-out exam
- Persisted adaptive model memory, keyed per challenge and script version
- The EC lab can start from the trained model with `--ec-load-model` — **read-only**,
  it can never write memory back, so experiments stay isolated

## 🖼️ Diagrams

<p align="center">
  <img src="diagrams/flow_genesis.png" width="420" alt="workflow flowchart" />
</p>
<p align="center">
  <em>Use case, DFD, and workflow diagrams live in <code>diagrams/</code> — regenerable with graphviz.</em>
</p>

## 🚀 Getting Started

### Prerequisites
- Python 3.10+ — **zero third-party dependencies**
- Optional: [Graphviz](https://graphviz.org/) for regenerating the diagrams

### Train Genesis to survive lava

```bash
python -m genesis --train-until-benchmark --challenge lava_pool
python -m genesis --benchmark lava_pool --frozen-model   # held-out exam
```

### Torture it in the lab (isolated, memory-safe)

```bash
python -m genesis --ec-dashboard --ec-challenge dynamic --ec-challenge lightning_strike
```

Then type the whole disaster in one line:

```
tempo 40 ; bolt 5 4 8 ; use lava_pool ; dunk 1 1200 0.5 5 ; step 40 ; use lightning_strike ; bolt 3 7 3.0 ; step 20 ; bolt 100 1 50000
```

### Explore a 3D place

```bash
python -m genesis --check-place examples/flood.py
python -m genesis --place-run --place flood
```

### Run the test suite

```bash
python -m unittest discover -s tests
```

## 📂 Project Structure

```text
genesis-x/
├── genesis/
│   ├── core/            # 🧠 Organism, gated memory, deterministic RNG
│   ├── sandbox/         # 🌋 Challenge & place world engines
│   ├── ec_lab.py        # 🎮 Interactive control lab
│   ├── ec_dashboard.py  # 💓 Realtime TUI dashboard (braille ECG)
│   ├── benchmark.py     # 🎓 Training & frozen held-out exams
│   └── __main__.py      # 🚀 CLI entry point
├── examples/            # 🧪 User-authorable challenge & place scripts
├── diagrams/            # 📊 Graphviz use case, DFD & workflow diagrams
├── tests/               # ✅ 93 unit tests (std-lib unittest, tempdirs only)
└── AGENTS.md            # 📐 Architecture rules (Indonesian)
```

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| **Python 3.12 (stdlib only)** | Everything — no external dependencies at all |
| **unittest** | 93 tests, all file I/O in temp directories |
| **ANSI/VT sequences** | Flicker-free realtime TUI with synchronized frames |
| **Braille Unicode** | ECG reward trace rendering (3 rows × 78 columns) |
| **Graphviz** | Use case / DFD / flowchart diagram generation |

## 📐 Design Principles

1. **The organism is honest by construction** — evaluator targets and rewards flow to the
   evaluator, never to the learner.
2. **Everything reproducible per seed** — same seed, same transcript, same world.
3. **Experiment-specific numbers live in `examples/`** — the core engine stays generic and
   config-driven; nothing about lava or lightning is hardcoded.
4. **Experiment memory is sacred** — the EC lab reads trained models but can never write them.

## 📄 License

Personal research project — reuse the ideas, credit the slime. 🟢
