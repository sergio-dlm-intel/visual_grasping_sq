# Superquadrics enter the World model as per-episode Shape context, not predicted state

The World model state holds only joint positions and velocities, plus the pose and velocity of each Movable object. Superquadrics enter as Shape context: one set of Object tokens per object, fixed for the episode and moved only by that object's pose. The SuperMimic analogue is "every motion is executed by the same humanoid": here every Task is the same arm plus objects described in one shape language. This lets one World model share what it learns across objects and Tasks.

## Considered Options

- **Give each superquadric its own pose in the state.** Needed for articulated objects (e.g. the coffee lid). Deferred until a Task requires it.
- **Have the World model predict the superquadric parameters themselves, shape included.** Rejected: for rigid objects the shape does not change, so predicting it only adds error.
