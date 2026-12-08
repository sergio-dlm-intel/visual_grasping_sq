# One shape backbone, trained only by the World model; policy and critic read it with stop-gradient

Each object's Object tokens are encoded by a single per-object self-attention backbone, trained only by the World-model loss on both clean and noisy tokens. The policy and critic consume its output with stop-gradient, and the World model, the policy and the critic each have their own cross-attention head with its own queries. In the drill PPO analysis, shape learned from RL gradients alone ended up relying on ghost slots (zeroing them dropped success to 0.50) and its attention did not depend on the state. The World-model prediction loss is a dense, supervised signal about contact. The Shape context is fixed for the episode, so the backbone runs once per episode, not once per imagined step.

## Considered Options

- **A separate encoder for each network.** Kept as an ablation on Stack.
- **A fully shared encoder that every loss updates (TD-MPC2 style).** Rejected: the policy's backpropagation-through-time gradients have high variance and would shift the World model's features. World-model error would then rise and break every downstream update.
