# Plan: Superquadric world-model tracking on MimicGen

Created 2026-12-02. Comes out of the grilling sessions of 2026-11-27 to 2026-12-02. Vocabulary: [GLOSSARY.md](../GLOSSARY.md). Decision records: [docs/adr/](adr/).

## Goal
Apply SuperMimic ([references/supermimic.md](../references/supermimic.md)) to a Franka arm:
- **Learning method:** a Tracking policy trained by backpropagation-through-time through a learned, differentiable World model.
- **Data:** MimicGen demos used as References.
- **Shapes:** superquadrics give the World model one shape language across objects and Tasks.

SuperMimic lists "no object interaction" as its open limitation. This track is aimed at exactly that.

This is a new track alongside the drill/PPO track in the [Oct-06 plan](2026-10-06_superquadric-grasping-plan.md). Drill S1 is frozen at its current results, and Genesis/PPO serves as the baseline pipeline.

## Decisions

**Simulator, robot, data**
- **Simulator:** MuJoCo Warp, run from a separate Python 3.11 environment `.venv-mjw` ([ADR 0001](adr/0001-mujoco-warp-for-world-model-track.md)). Genesis is the fallback.
  - That environment pins the CUDA 12 build of Warp, because the lab's driver 560 is too old for the default CUDA 13 build.
- **Robot:** the Panda from the MimicGen scenes.
- **Actions:** absolute joint setpoints around a default pose, plus one gripper command that drives both fingers in mirror. Control runs at 20 Hz. MimicGen's recorded actions are discarded ([ADR 0002](adr/0002-joint-setpoint-actions-not-mimicgen-actions.md)).
- **References:** MimicGen *core* D0 sets, 1000 demos per Task, split 900 train / 100 held out. The Variant D1 comes after D0 passes.
- **How the demos are used:** only as References and as reset points, with SuperMimic's return-based reset sampling. They do not seed the replay buffer.
- **Task order:** Stack → Square → Threading → ThreePieceAssembly. All four are built entirely from primitive shapes (boxes, cylinders, capsules).

**Scene objects**
- **Movable object vs. Fixture:** a body whose pose never changes across a Task's demos is a Fixture; the others are Movable objects.
- **Parked bodies:** bodies parked out of the scene are removed, e.g. Square's unused round nut at (10, 10, 10).

**What is tracked**
- **Tracking target:** the policy tracks both parts of the Reference. The Object reference carries the main reward; the Robot reference adds weaker shaping.
- **Reward:** BeyondMimic-style exponential tracking terms with these weights:

  | Term | Weight |
  |---|---|
  | Movable-object position | 1.0 |
  | Movable-object orientation | 1.0 |
  | End-effector position | 0.5 |
  | End-effector orientation | 0.5 |
  | Joint positions | 0.25 |
  | Gripper | 0.25 |

  Plus penalties on action smoothness and joint limits. Kernel widths are tuned on Stack.
- **Termination:** any of the following ends the episode. The World model predicts termination as a probability.
  - a Movable object's position error above 5 cm;
  - a Movable object's orientation error above 0.8 rad;
  - end-effector position error above 15 cm.

**World model**
- **State**, in the robot-base frame:
  - arm and finger joint positions and velocities (9 + 9);
  - for each Movable object, the pose of its Object frame (position plus 6-D rotation) and its linear and angular velocity;
  - room for up to 3 objects, with unused slots masked.

  The model predicts the change from the current state.
- **Sim context:** object friction, object mass, object centre-of-mass offset, and arm joint-calibration offsets. No pushes.
- **Shape context:** superquadrics are per-episode Shape context, not predicted state ([ADR 0003](adr/0003-superquadrics-as-shape-context.md)).
  - Each object gets 16 Object tokens from SuperDec, run on dense mesh samples. On ThreePieceAssembly the approximation is accepted.
  - Exact conversion from the primitive shapes (adjacent boxes merged) serves as a check and as an upper bound.
  - Ghost slots are masked out of attention. This **reverses** the Oct-06 rule "all 16 slots, no filtering", because in the drill policy zeroing the ghosts dropped success to 0.50 (`logs/drill_s1/analysis/attention`).

**Shape encoding** ([ADR 0004](adr/0004-shared-shape-backbone-world-model-trained.md))
- **Shape backbone:**
  - a per-object self-attention encoder over the Object tokens;
  - trained only by the World-model loss, on both clean and noisy tokens;
  - read by the policy and the critic with stop-gradient;
  - run once per episode.
- **World-model cross-attention:**
  - Queries from the finger pads and the end-effector attend to each object's tokens, expressed in the query's frame.
  - Each Movable object attends to the tokens of the other objects and of the Fixtures, expressed in its own frame.
- **Policy and critic cross-attention:** the query is the end-effector state plus the next Reference frame. Tokens are expressed in the end-effector frame.

**Policy**
- **Observation:**
  - the last 10 frames of joint positions, joint velocities and previous action, with noise;
  - the current pose of each Movable object, with noise;
  - the Shape context.
- **Goal:** the next 10 Reference frames, each with joints, end-effector pose and object poses, expressed relative to the current state.
- **Critic:** also sees the Sim context and the World-model state.

**Settings and evaluation**
- **Hyperparameters:** SuperMimic's Table A.5, scaled down for one RTX 2080 Ti (11 GB):

  | Setting | Value |
  |---|---|
  | Parallel environments | 2048 |
  | World model | MLP (1024, 1024, 1024) |
  | Imagined rollouts per update | 2048 |
  | Imagination horizon H | 32 |
  | World-model fit window k | 8 |

  Raise them only if World-model error proves limited by capacity.
- **Success metric:** robosuite's own success check for the Task, at the end of the Reference, plus normalized return.
- **Baseline:** PPO in the same MuJoCo Warp environment (same reward, observation and evaluation) on 1, 4 and 8 GPUs, compared against the World-model method on 1 GPU.
- **Scope:** simulation only. The real Franka, an interface driven only by an object goal, and per-superquadric poses for articulated objects are future work.

## Evidence so far
- **MuJoCo Warp on an RTX 2080 Ti (2026-11-30):** works with Python 3.11 and the CUDA 12 Warp build (`warp-lang 1.20.0+cu12`, `mujoco-warp 4.0.1`).
  - Box-on-plane scene: about 3.0M steps/s at 1024 parallel envs, with CUDA graph capture.
  - Test robot (7-joint arm, gripper with an equality constraint and a tendon, mesh/cylinder/capsule objects, Newton solver, elliptic friction): about 1.0M steps/s.
  - First kernel compilation takes 34–172 s; compiled kernels are cached.
  - The scratch environment and scripts are in `/tmp/mjwarp_*`.
- **MimicGen source demos (`~/data/mimicgen/source/`): common format**
  - robosuite 1.4.1, Panda, `OSC_POSE` controller, 20 Hz, elliptic friction.
  - Joint positions are stored directly (`robot0_joint_pos`).
  - `states` = [time, qpos, qvel], with object quaternions stored w-first (wxyz).
  - The gripper's two fingers are separate slide joints with no coupling between them.
  - No task object uses a mesh.
- **MimicGen source demos: per Task**

  | Task | Demo length (mean) | Objects |
  |---|---|---|
  | Stack | 100 | two boxes, 2 cm and 2.5 cm half-size |
  | Square | 143 | nut = 5 boxes, with a ring hole that leaves ~6.75 mm clearance per side; square peg (box) and round peg (cylinder) |
  | Threading | 210 | needle 2 boxes, 5 mm thick; tripod 25 boxes and capsules, apparently held still |
  | ThreePieceAssembly | 311 | base 16 cubes (heavy, looks fixed in D0); pieces of 15 and 22 cubes |

- **Core D0 sizes:** Stack 1.1 GB, Square 1.6 GB, Threading 1.8 GB, ThreePieceAssembly 3.3 GB.

## Stages (each with a go/no-go check)

**M0. Environment and scene import**
- Create `.venv-mjw`. Load the Stack scene XML stored in the demos into MuJoCo Warp.
- Replace robosuite's torque actuators with low-gain joint PD.
- Go:
  - the model loads into MuJoCo Warp without errors;
  - joint-PD playback of a Robot reference tracks within a few degrees;
  - at least 100k env-steps/s at 2048 envs.

**M1. Reference and Shape-context pipeline**
- Download the core D0 sets for the four Tasks.
- Extract Robot and Object references. Classify each body as Movable object or Fixture. Make the 900/100 split.
- Build each object's Shape context with SuperDec and with exact conversion.
- Feasibility filter: drop any Reference whose Object reference cannot be replayed in MuJoCo 4.0, as SuperMimic does in its Appendix E.
- Go:
  - Stack Shape context matches the exact conversion;
  - Movable/Fixture classes match the scene's free joints, minus the bodies the demos show held still;
  - feasible References ≥ 95%.

**M2. World model alone on Stack**
- Fit on rollouts from a joint-PD policy that replays the Robot reference with action noise.
- Go: 8-step prediction error comparable to SuperMimic's (normalized; define the nominal error at M0).

**M3. Full loop on Stack**
- World model, policy and critic trained together.
- Go: held-out success ≥ 0.9.

**M4. Encoder ablation on Stack**

| Variant | Encoders | Shape readout | Ghost slots |
|---|---|---|---|
| Default | shared backbone, stop-gradient | cross-attention | masked |
| Separate | one per network | cross-attention | masked |
| Mean-pool | shared backbone | mean-pool | masked |
| No mask | shared backbone | cross-attention | not masked |

- Measure World-model error and held-out success for each.
- Reuse `rl_lab/scripts/analyze_token_attention.py`.
- The winner goes forward to M6.

**M5. PPO baseline on Stack**
- 1, 4 and 8 GPUs, against M3 on 1 GPU.

**M6. All four Tasks jointly**
- One World model and one policy.
- Go:
  - World-model error stays flat as Tasks are added (SuperMimic's Fig. 3(c));
  - success on each Task is ≥ 0.8.

**M7. The D1 Variant**
- Evaluate the M6 policy on D1 as-is; train on D1 if needed.

## Main risks
1. **Actuator swap:** replacing robosuite's torque actuators with joint PD changes how the arm behaves.
2. **Physics differences:** dynamics differ between MuJoCo 2.3 and 4.0, so some References may be infeasible. The M1 filter handles this.
3. **Thin features and tight fits:** the 5 mm needle and the ~6.75 mm nut–peg clearance demand precise contact prediction from a float32 World model.
4. **Shape approximation:** SuperDec may fill in the nut's ring hole or merge ThreePieceAssembly's cubes. The World model then sees a shape that differs from the simulated one.
5. **GPU memory:** backpropagation through 32 imagined steps with cross-attention must fit in 11 GB. Fallback: H = 16, which works with a critic per SuperMimic's Fig. 4.
6. **New environment:** torch and Warp interop has not been tested in `.venv-mjw`. MuJoCo Warp does not auto-reset worlds whose physics become unstable, so a guard is needed, as in the Genesis env.

## Defaults to tune on Stack (not design decisions)
Sensor noise magnitudes, object-pose and token noise, PD gains, reward kernel widths, termination thresholds.
