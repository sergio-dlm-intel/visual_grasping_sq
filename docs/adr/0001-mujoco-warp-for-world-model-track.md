# MuJoCo Warp, not Genesis, for the world-model tracking track

The world-model tracking track simulates in MuJoCo Warp, while the drill/PPO track stays on Genesis. MimicGen ships every scene as MuJoCo XML, which MuJoCo Warp loads almost as-is. SuperMimic also uses MuJoCo Warp. Rebuilding the scenes in Genesis would mean porting every Task by hand.

## Consequences

- MuJoCo Warp needs Python 3.11 or newer and Warp's CUDA 12 build. The CUDA 13 build needs driver R580 or newer, and the lab runs driver 560. So this track lives in its own environment (`.venv-mjw`), separate from the Genesis environment.
- Genesis is the fallback if MuJoCo Warp blocks progress.
