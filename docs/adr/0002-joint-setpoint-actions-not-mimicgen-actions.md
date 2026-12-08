# Joint-setpoint actions; MimicGen's recorded actions are discarded

The Tracking policy outputs absolute joint setpoints around a default pose for the arm, plus one mirrored gripper command, at 20 Hz. MimicGen records 7-D end-effector deltas that robosuite's operational-space controller (`OSC_POSE`) executes. We keep only the joint and object trajectories from each demo, as References and reset points.

## Considered Options

- **Re-implement robosuite's operational-space controller (`OSC_POSE`) in the new simulator, so the recorded actions can be reused** (e.g. to pre-fill the replay buffer). Rejected: porting the controller is costly, and the dynamics differ anyway (MuJoCo 2.3 versus 4.0), so the recorded actions would not reproduce the demos. SuperMimic fits its World model only on data the policy collects itself.
