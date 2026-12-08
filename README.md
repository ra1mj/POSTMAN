# POSTMAN

POSTMAN is a manager-based MuJoCo / `mjlab` framework for reinforcement
learning and whole-body control (WBC) of wheeled mobile manipulators. It supports
both **Gento Luna V3 680** (25-DoF wheeled dual-arm humanoid with a 6-DoF waist
pantograph, textured `mujoco_warp` industrial workcell, Holiday Robotics
`FlashSAC` RL, and Gento DDS deployment) and **TIAGo++** (floating base, four
wheel actuators, lift, head, two 7-DoF arms, and two grippers).

The repository has two execution paths:

- A dependency-light CPU reference path for UMMR, WBC, task registration,
  vectorized rollouts, and regression tests.
- A native `mjlab` / `mujoco_warp` path for GPU-parallel industrial scenes
  (`Postman-Luna680-IndustrialCell` with `FlashSAC` & `RSL-RL PPO`), `ArmReach`
  tasks, Viser visualization, and task registration through `mjlab.tasks`.

## Install

Use Python 3.12 on the tested Apple Silicon setup or Python 3.10+ on a Linux
workstation.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[all]'
```

The tested environment is:

| Component | Version |
| --- | --- |
| Python | 3.12.14 |
| MuJoCo | 3.11.0 |
| mjlab | 1.6.0 |
| MuJoCo Menagerie | 2026.9.0 |
| MuJoCo Warp | 3.11.0 |
| PyTorch | 2.14.1 |
| RSL-RL | 5.4.2 |

On Apple Silicon, mjlab/Warp uses its CPU device. CUDA training requires a
Linux/NVIDIA machine.

## Get the TIAGo++ model

POSTMAN resolves the pinned Menagerie package automatically when
`mujoco-menagerie` is installed. The first command that needs the model places
it in the user cache:

```bash
postman-validate
postman-mujoco-smoke --steps 500
```

To use a local XML explicitly, set:

```bash
export POSTMAN_TIAGO_PP_MJCF=/absolute/path/to/scene_position.xml
```

The model metadata and provenance are documented in
[`assets/robots/tiago_pp/README.md`](assets/robots/tiago_pp/README.md).

## Gento Luna V3 680

![Luna 680 Industrial Workcell Overview](docs/images/luna_industrial_overview.png)

The `Postman-Luna680-IndustrialCell` task runs **Gento Luna V3 680** end to end
inside a textured, multi-light factory workcell on `mjlab` + `mujoco_warp`,
combining coupled 25-DoF whole-body control with Holiday Robotics **`FlashSAC`**
off-policy reinforcement learning and Gento DDS hardware teleoperation:

- **Textured Industrial Cell (`src/postman/tasks/industrial_cell/`)**: Epoxy
  flooring, hazard-chevron skewed overhead cable-tray gantry, randomizable
  safety bollards, roller conveyor, cantilevered stainless workstation, PLC
  cabinet with dynamic amber/green Andon stack light, and a 2-compartment
  VDA-KLT 4115 parts tote requiring bimanual pocket form-closure.
- **Coupled 25-DoF Whole-Body Control**: Pure-PyTorch batched forward
  kinematics + CoM Jacobian solves a 10-D task-space residual (chassis planar
  twist, bilateral SE(3) wrist offsets, sagittal waist crouch) into
  jerk-limited wheel + upper-body damped-least-squares trajectories.
- **Holiday Robotics `FlashSAC`**: Inverted residual unit-norm blocks with
  `BatchNorm1d`, distributional HL-Gauss twin Q-critics, asymmetric 100-D actor /
  114-D privileged critic observations, `RewardNormalizer`, `ZetaNoise`, and
  BF16 replay — achieving **99.61%** wide-domain success with **6.47 mm** median
  docking accuracy on an RTX 4090.

| Extreme-DR Skewed Gantry Clearance (1.42–1.48 m) | Matched-Budget Benchmark: RSL-RL PPO vs FlashSAC |
| :---: | :---: |
| ![Luna 680 Extreme-DR Gantry Ducking](docs/images/luna_industrial_gantry_dr.png) | ![RSL-RL PPO vs FlashSAC Tote Docking Duel](docs/images/luna_industrial_algo_duel.png) |

### Wide-Domain 256-Episode Benchmark (`eval_seed=20261201`)

| Policy / Suite (256 eps) | Success | Docked | Collision | Median Pos Err | P90 Pos Err | Median Yaw Err | Gantry Clear (Min / P05 / Med) | Peak Roll | Power | Return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nominal_wbc_guide` (No RL) | 0.39% | 0.39% | 0.78% | 225.20 mm | 306.84 mm | 10.93° | +4.79 / +5.79 / +12.72 cm | 2.35° | 11.03 W | -6.10 |
| `rsl_rl_ppo_wide` (~3.15M steps) | 6.25% | 6.25% | 0.39% | 154.07 mm | 303.31 mm | 11.23° | +4.94 / +5.85 / +12.83 cm | 2.22° | 16.98 W | +2.47 |
| **`flash_sac_wide` (~3.07M steps)** | **99.61%** | **99.61%** | **0.39%** | **6.47 mm** | **11.25 mm** | **0.65°** | +0.89 / +2.28 / +6.32 cm | 2.67° | 12.63 W | **+49.44** |
| **`flash_sac_extreme_dr` (Heavy DR)** | **99.61%** | **100.00%** | **0.39%** | **7.76 mm** | **12.92 mm** | **0.53°** | -1.04 / +0.80 / +3.57 cm | 2.60° | 13.20 W | **+48.71** |

![FlashSAC vs RSL-RL PPO Training Curve](docs/images/luna_industrial_training_curve.png)

Train, re-evaluate, and render multi-camera EGL showcase videos:

```bash
python scripts/train_luna_industrial.py --algo both --num-envs 512 --flashsac-steps 6000 --ppo-iters 192 --eval-episodes 256
MUJOCO_GL=egl python scripts/luna_industrial_video.py
```

The Luna adapter also includes Gento DDS deployment for the six BODY axes, both
arms, head, and RDK chassis, as well as a **35-capsule CBF-QP + hard backtracking
zero-self-collision shield**, **CAPS/L2C2 smooth trajectory RL**, and a **bilingual
natural language + REST/Web/Python unified control interface**. See
[Luna 680 docs, benchmarks, and DDS deployment](docs/luna_680.md) and
[Zero Self-Collision, Smooth Trajectory & Language Control Architecture](docs/paper_survey_and_architecture.md).

## Run the CPU reference path

```bash
python -m pytest -q
ruff check src tests scripts

python -m postman.scripts.train \
  --task tiago_pp_bimanual_reach \
  --num-envs 32 \
  --steps 1000 \
  --output outputs/postman_policy.npz

python -m postman.scripts.play \
  --task tiago_pp_bimanual_reach \
  --checkpoint outputs/postman_policy.npz \
  --steps 500
```

This path uses the NumPy smoke policy and is intended to validate UMMR shapes,
WBC constraints, reset behavior, reward terms, and vectorized environment
interfaces. It is not a replacement for MuJoCo Warp training.

## Run native mjlab tasks

After installing the package with `pip install -e .`, POSTMAN tasks are visible
to mjlab:

```bash
list-envs --keyword Postman
```

Available tasks:

| Task | Purpose |
| --- | --- |
| `Postman-Luna680-IndustrialCell` | Gento Luna V3 680 textured industrial bay with 10-D task-space -> 25-DoF coupled DLS WBC, overhead gantry ducking, and bimanual KLT tote docking |
| `Postman-TiagoPP-ArmReach` | TIAGo++ scene with 21 position-controlled torso/head/arm/gripper joints and 4 wheel velocity actions |
| `Postman-TiagoPP-ArmReach-SimpleTable` | Same robot with the Apache-2.0 SimpleTable scene attached |

Run a short CPU PPO iteration:

```bash
train Postman-TiagoPP-ArmReach \
  --gpu-ids '[]' \
  --env.scene.num-envs 1 \
  --agent.max-iterations 1 \
  --agent.num-steps-per-env 48 \
  --agent.logger tensorboard \
  --agent.upload-model False \
  --log-root /tmp/postman_mjlab_train
```

On Linux/NVIDIA, omit `--gpu-ids '[]'` or select the desired GPU. The native task
uses a single 25-dimensional RL-WBC action: four wheel velocity targets followed
by 21 torso/head/arm/gripper position targets. The policy observes proprioception,
synthetic UMMR waypoint commands, and the previous actuator action. The command
generator and action term run at 100 Hz (`0.005 s` physics timestep with
`decimation=2`), with mass, friction, damping, actuator-gain and action-delay
randomization on reset. Native actions are clipped, rate-limited and smoothed;
invalid policy output uses a conservative base/lift/hold reference. The full
MuJoCo/Jacobian `TiagoTaskSpaceWbc` drives the interactive demo separately;
it is not yet the native PPO teacher. A PPO smoke run verifies the training
plumbing, not a trained manipulation policy.

## Open the visualization

Start a Viser browser viewer:

```bash
play Postman-TiagoPP-ArmReach-SimpleTable \
  --agent zero \
  --num-envs 1 \
  --device cpu \
  --viewer viser \
  --no-terminations True \
  --log-root /tmp/postman_tiago_view
```

Open [http://localhost:8080](http://localhost:8080). Stop the process with
`Ctrl-C`.

The scene contains the TIAGo++ model, a ground plane, and a table. The native
task exposes task-space command trajectories and a unified RL-WBC actuator action,
so mobile-base and bimanual coordination are trained together.

## Drag a hand and watch the whole body follow

The reference demo renders the complete TIAGo++ model in the browser and adds
draggable XYZ targets at both hands. The base, torso and arms are solved together
from the target command:

```bash
python scripts/hand_follow_demo.py
```

Open the printed local URL, drag either target, and use the **Active hand** and
**Pause simulation** controls to inspect the response. This demo uses the
task-space QP reference controller so the interaction is available before a
trained RL checkpoint exists.

The demo uses normal gravity and a floor at the wheel-contact height, with
continuous position setpoints and gravity compensation through the position
servos. See [demo instructions and response checks](docs/demo_hand_follow.md).

## Compose furniture scenes

The checked-in Apache-2.0 furniture subset includes a simple table, hinged
cabinet, sliding cabinet, oven, and microwave. See
[`configs/scene_catalog.json`](configs/scene_catalog.json) and
[`third_party/scenes/furniture_sim/SOURCE.md`](third_party/scenes/furniture_sim/SOURCE.md).

Validate a composed TIAGo++ scene:

```bash
python -m postman.scripts.compose_scene \
  --furniture third_party/scenes/furniture_sim/simpleTable.xml \
  --furniture third_party/scenes/furniture_sim/hingecabinet.xml \
  --steps 250
```

The composer uses MuJoCo `MjSpec.attach`, which preserves Menagerie mesh paths
and avoids broken nested XML relative paths.

## Control architecture

The native control path is:

```text
synthetic UMMR trajectory → RL-WBC policy → safety filter → 21 joint targets + 4 wheel velocities
```

The CPU reference path retains the residual/QP pipeline for fast regression
tests. The public task-space types are in
[`src/postman/representations/ummr.py`](src/postman/representations/ummr.py).
The trajectory utilities are in `src/postman/representations/trajectory.py`.
The task-space QP WBC and Pinocchio task seam are in
[`src/postman/wbc`](src/postman/wbc). The mjlab manager and RSL-RL integration
notes are in [`docs/mjlab_integration.md`](docs/mjlab_integration.md).

## Project layout

```text
src/postman/luna/              Gento Luna V3 680 MuJoCo kinematics, control, and DDS bridge
src/postman/representations/   UMMR-1.0 state/action/command types
src/postman/wbc/               QP WBC, impedance control, task builders
src/postman/envs/              CPU manager env, registry, vectorized runner
src/postman/asset_zoo/robots/  Unitree-style robot constants/entity configs (TIAGo++, Luna 680)
src/postman/tasks/             Unitree-style env_cfgs/rl_cfg/task registration (ArmReach, IndustrialCell)
src/postman/robots/            TIAGo++ metadata and asset resolution
src/postman/sim/               MuJoCo adapter, scene composer, mjlab bridge
src/postman/rl/                smoke policy, RSL-RL adapter, distillation
third_party/scenes/            licensed furniture assets
tests/                         unit, scene, vectorization, industrial-cell, and WBC tests
```

## Validation status

The current `main` branch has been validated with:

- `pytest`: 47 passed, 2 skipped (2 DDS/SDK tests require `POSTMAN_GENTO_TEST_BUILD`; includes 4 `Postman-Luna680-IndustrialCell` & `FlashSAC` CPU regression tests)
- `ruff check src tests scripts`: clean
- Luna 680 Industrial Cell (`FlashSAC` on RTX 4090 `mujoco_warp`): 99.61% wide-domain success, 0.39% collision, 6.47 mm median docking error over 256 held-out episodes
- MuJoCo TIAGo++ smoke: 500 stable steps, `nq=32`, `nv=31`, `nu=25`
- TIAGo++ + SimpleTable + HingeCabinet composition: compiled and stepped
- mjlab/RSL-RL CPU PPO: one iteration smoke completed (no converged RL policy)
- Hand demo: 5-second gravity/contact hold, bilateral physical target tracking
- Left hand +12 cm forward/+8 cm up: 1-second error 1.10 cm at approximately 100 Hz

See [`licenses/dependency-audit.md`](licenses/dependency-audit.md) for the
tested environment and license policy.
