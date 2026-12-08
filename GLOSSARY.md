# Visual Grasping

Robot-arm manipulation where objects are described by superquadrics, learned either with model-free RL or with a tracking policy trained through a learned world model.

## Tracking

**Reference**:
A time-indexed trajectory taken from one demo, which a **Tracking policy** is rewarded for reproducing. It is made of a **Robot reference** and an **Object reference**.
_Avoid_: motion clip, mocap, target trajectory

**Robot reference**:
The arm and gripper joint positions over time within a **Reference**. It gives weaker shaping reward than the **Object reference**.

**Object reference**:
The pose of each **Movable object**'s **Object frame** over time within a **Reference**. Tracking it is the main task reward.

**Tracking policy**:
A policy conditioned on upcoming **Reference** frames that outputs joint setpoints for the arm and gripper.
_Avoid_: mimic policy, tracker (on its own)

**Task**:
A MimicGen task (e.g. Stack, Square). **Variant** refers to its reset-distribution width (D0, D1, D2).

## World model

**World model**:
A learned, differentiable predictor of the next robot and object state, given the current state, an action, the **Sim context** and the **Shape context**.
_Avoid_: dynamics net, surrogate, neural simulator

**Imagined rollout**:
A short sequence of states produced by the **World model** under the **Tracking policy**, starting from a state logged in the simulator.
_Avoid_: dream, imagination trajectory

**Sim context**:
The per-episode physical parameters randomized in the simulator (e.g. friction, mass, centre of mass). They are fixed within an episode.
_Avoid_: domain-randomization params, privileged info

**Shape context**:
The **Object tokens** of every object in the scene, expressed in each object's **Object frame**. They are fixed for the episode and moved only by the object's pose.
_Avoid_: shape state, geometry latent

## Objects

**Object token**:
One superquadric slot of an object's decomposition: scale, shape exponents, rotation, translation and existence probability.
_Avoid_: primitive, SQ slot

**Ghost slot**:
An **Object token** whose existence probability is below 0.5. It is not part of the object's shape.
_Avoid_: empty slot, padding

**Shape backbone**:
The per-object encoder of **Object tokens**. It is shared by the **World model**, the policy and the critic, and trained only by the **World model**.

**Object frame**:
The frame of an object with its origin at the volume centroid of its superquadric union. Its axes are aligned with the world frame at reset.

**Movable object**:
An object whose pose changes within the demos of a **Task**. Its pose and velocity are part of the **World model** state.
_Avoid_: free object, dynamic object

**Fixture**:
An object whose pose never changes within the demos of a **Task** (e.g. table, peg). It appears only in the **Shape context**, at a pose fixed for the episode.
_Avoid_: static object, obstacle
