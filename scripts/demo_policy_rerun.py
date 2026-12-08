"""
Real-time Rerun playback of a PPO checkpoint on a Genesis Franka task (cube PickCube or drill pick-and-place).

Debugging / qualitative tool only: one env, so NOT the frozen evaluation protocol. Use
submodules/rl_lab/scripts/eval_ppo.py for numbers.

Robot and object meshes follow the simulator; for the drill the policy's Object tokens are drawn as ellipsoids
(real slots solid, Ghost slots as wireframes) at the pose the policy sees.

Examples:
    # Headless server: web viewer; forward ports 9090 and 9876 (VS Code does it automatically)
    python scripts/demo_policy_rerun.py --rr serve
    python scripts/demo_policy_rerun.py --task drill --model_path submodules/rl_lab/logs/ppo_genesis_drill/<run>/iter_1000.pt
    # Viewer on this machine (needs a display)
    python scripts/demo_policy_rerun.py --rr spawn
    # Native viewer on your laptop: run `rerun` there, then `ssh -R 9876:localhost:9876 <server>`
    python scripts/demo_policy_rerun.py --rr connect
    # Record to file
    python scripts/demo_policy_rerun.py --rr save --rr_path logs/demo.rrd --speed 0
"""

import argparse
import time
from pathlib import Path
from urllib.parse import quote

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import torch

from rl_lab import superquadrics
from rl_lab.envs.registry import TASKS, make_env
from rl_lab.geometry import matrix_to_quat
from rl_lab.rl.evaluation import EVAL_SEED_BASE
from rl_lab.rl.ppo import PPOAgent
from rl_lab.rl.ppo_config import CONFIGS

ROOT = Path(__file__).resolve().parents[1]
RL_LAB_LOGS = ROOT / "submodules" / "rl_lab" / "logs"
DEFAULT_MODELS = {
    "cube": RL_LAB_LOGS / "ppo_genesis/26_10_08_13_19_49_franka_seed42_gamma0.95/iter_500.pt",
    "drill": RL_LAB_LOGS / "ppo_genesis_drill/26_10_26_11_10_47_drill_reach-surface_seed42_gamma0.98/iter_1000.pt",
}
ACTION_NAMES = [f"joint{i}" for i in range(1, 8)] + ["gripper"]


def wxyz_to_xyzw(q):
    return np.asarray(q)[..., [1, 2, 3, 0]]


def to_np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def init_rerun(args):
    blueprint = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial3DView(name="scene", origin="world"),
                rrb.Spatial2DView(name="render camera", origin="cameras/render"),
                row_shares=[3, 2],
            ),
            rrb.Vertical(
                rrb.TimeSeriesView(name="reward / value", origin="plots/reward"),
                rrb.TimeSeriesView(name="distances [m]", origin="plots/dist"),
                rrb.TimeSeriesView(name="flags", origin="plots/flags"),
                rrb.TimeSeriesView(name="actions", origin="plots/action"),
                rrb.TextLogView(name="episodes", origin="log"),
            ),
            column_shares=[3, 2],
        ),
        collapse_panels=True,
    )
    rr.init("rl_lab_policy_demo", default_blueprint=blueprint)
    if args.rr == "spawn":
        rr.spawn(default_blueprint=blueprint)
    elif args.rr == "serve":
        uri = rr.serve_grpc(grpc_port=args.grpc_port, default_blueprint=blueprint)
        rr.serve_web_viewer(web_port=args.web_port, open_browser=False, connect_to=uri)
        # '+' in a query string decodes to a space, so the gRPC URL must be percent-encoded.
        url = quote(uri.replace("127.0.0.1", "localhost"), safe="")
        print(f"Web viewer: http://localhost:{args.web_port}/?url={url}")
        print(f"(forward ports {args.web_port} and {args.grpc_port} if running remotely)")
    elif args.rr == "connect":
        rr.connect_grpc(args.rr_url, default_blueprint=blueprint)
    else:
        Path(args.rr_path).parent.mkdir(parents=True, exist_ok=True)
        rr.save(args.rr_path, default_blueprint=blueprint)
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)


def entity_vgeoms(env):
    return {"robot": env.robot.vgeoms, "object": env.object.vgeoms}


def log_static_scene(env):
    for name, vgeoms in entity_vgeoms(env).items():
        for i, vg in enumerate(vgeoms):
            mesh = vg.get_trimesh()
            colors = mesh.visual.vertex_colors[:, :3] if mesh.visual.kind == "vertex" else None
            rr.log(
                f"world/{name}/{i}",
                rr.Mesh3D(
                    vertex_positions=vg.init_vverts,
                    triangle_indices=vg.init_vfaces,
                    vertex_colors=colors,
                    albedo_factor=None if colors is not None else (200, 200, 210),
                ),
                static=True,
            )
    rr.log("world/tcp", rr.TransformAxes3D(axis_length=0.03), static=True)


def log_tokens(tokens):
    """Object tokens (P, 18) as ellipsoids with each superquadric's semi-axes: real slots solid, ghosts wireframe."""
    sq = superquadrics.unpack(tokens)
    real = to_np(superquadrics.real_mask(tokens))
    quats = wxyz_to_xyzw(to_np(matrix_to_quat(sq.rotation)))
    for label, sel, fill in (("real", real, "Solid"), ("ghost", ~real, "MajorWireframe")):
        rr.log(
            f"world/tokens/{label}",
            rr.Ellipsoids3D(
                centers=to_np(sq.translation)[sel],
                half_sizes=to_np(sq.scale)[sel],
                quaternions=quats[sel],
                colors=(80, 160, 255) if label == "real" else (150, 150, 150),
                fill_mode=fill,
            ),
        )


def log_step(env, action, reward, value, info, log_camera):
    for name, vgeoms in entity_vgeoms(env).items():
        for i, vg in enumerate(vgeoms):
            pos, quat = to_np(vg.get_pos()[0]), to_np(vg.get_quat()[0])
            rr.log(f"world/{name}/{i}", rr.Transform3D(translation=pos, quaternion=wxyz_to_xyzw(quat)))

    tcp_pos, tcp_quat = (to_np(x[0]) for x in env.tcp_pose())
    obj = to_np(env.object.get_pos()[0])
    goal = to_np(env.goal_pos[0])
    rr.log("world/tcp", rr.Transform3D(translation=tcp_pos, quaternion=wxyz_to_xyzw(tcp_quat)))
    placed = bool(to_np(info["is_obj_placed"])[0])
    rr.log("world/goal", rr.Points3D([goal], radii=env.goal_thresh, colors=(40, 200, 80) if placed else (60, 120, 255)))
    rr.log("world/tcp_to_obj", rr.LineStrips3D([[tcp_pos, obj]], colors=(255, 200, 0), radii=0.001))
    if hasattr(env, "world_tokens"):
        log_tokens(env.world_tokens()[0])

    rr.log("plots/reward/reward", rr.Scalars(float(reward)))
    rr.log("plots/reward/value", rr.Scalars(float(value)))
    rr.log("plots/dist/tcp_to_obj", rr.Scalars(float(np.linalg.norm(obj - tcp_pos))))
    rr.log("plots/dist/obj_to_goal", rr.Scalars(float(np.linalg.norm(goal - obj))))
    rr.log("plots/dist/obj_z", rr.Scalars(float(obj[2])))
    for flag in ("is_grasped", "success", "is_robot_static"):
        rr.log(f"plots/flags/{flag}", rr.Scalars(float(to_np(info[flag])[0])))
    for name, a in zip(ACTION_NAMES, to_np(action[0])):
        rr.log(f"plots/action/{name}", rr.Scalars(float(a)))
    if log_camera:
        rr.log("cameras/render", rr.Image(env.render()[0]).compress(jpeg_quality=85))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=TASKS, default="cube")
    parser.add_argument("--reach", choices=("surface", "grasp"), default="surface", help="drill reward variant")
    parser.add_argument("--model_path", default=None, help="default: the task's reference checkpoint")
    parser.add_argument("--num_episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=EVAL_SEED_BASE, help="Episode i uses seed + i.")
    parser.add_argument("--stochastic", action="store_true", help="Sample actions (policy as trained) instead of the mean.")
    parser.add_argument("--speed", type=float, default=1.0, help="Real-time factor; 0 = as fast as possible.")
    parser.add_argument("--no_camera", action="store_true", help="Skip the rendered camera image.")
    parser.add_argument("--camera_res", type=int, nargs=2, default=(640, 480))
    parser.add_argument("--rr", default="serve", choices=["spawn", "serve", "connect", "save"])
    parser.add_argument("--rr_url", default="rerun+http://127.0.0.1:9876/proxy")
    parser.add_argument("--rr_path", default=str(ROOT / "logs" / "demo_policy.rrd"))
    parser.add_argument("--grpc_port", type=int, default=9876)
    parser.add_argument("--web_port", type=int, default=9090)
    args = parser.parse_args()

    render_res = None if args.no_camera else tuple(args.camera_res)
    env = make_env(args.task, 1, render_res=render_res, reach=args.reach)
    device = env.device
    model_path = Path(args.model_path or DEFAULT_MODELS[args.task])
    agent = PPOAgent(CONFIGS[args.task], env.single_observation_space.shape[0], env.single_action_space.shape[0], device)
    iteration = agent.load(str(model_path))
    agent.eval_mode()
    print(f"Loaded {model_path} (iteration {iteration}), std={torch.exp(agent.actor.log_std).mean().item():.3f}")

    init_rerun(args)
    log_static_scene(env)
    dt = env.control_timestep
    gen = torch.Generator(device=device).manual_seed(args.seed)
    frame = n_success = 0

    try:
        for ep in range(args.num_episodes):
            with torch.inference_mode():
                obs, _ = env.reset(seed=args.seed + ep)
            ep_return, done, t, first_success = 0.0, False, 0, None
            t_start = time.perf_counter()
            while not done:
                with torch.inference_mode():
                    action = agent.predict_action(obs)
                    if args.stochastic:
                        noise = torch.randn(action.shape, generator=gen, device=device)
                        action = torch.clamp(action + torch.exp(agent.actor.log_std) * noise, -1.0, 1.0)
                    value = agent.critic(obs)
                    obs, reward, terminated, truncated, info = env.step(action)
                done = bool((terminated | truncated)[0])
                # on the last step the env has already auto-reset; the finished episode's info is in final_info
                step_info = info["final_info"] if done else info
                t += 1
                frame += 1
                ep_return += float(reward[0])
                if first_success is None and bool(step_info["success"][0]):
                    first_success = t

                rr.set_time("frame", sequence=frame)
                rr.set_time("sim_time", duration=frame * dt)
                rr.set_time("episode", sequence=ep)
                rr.set_time("ep_step", sequence=t)
                log_step(env, action, reward[0], value[0], step_info, render_res is not None)

                if args.speed > 0:
                    lag = t_start + t * dt / args.speed - time.perf_counter()
                    if lag > 0:
                        time.sleep(lag)

            success = first_success is not None
            n_success += success
            msg = (f"episode {ep:03d} seed={args.seed + ep} return={ep_return:.2f} len={t} "
                   f"success={success} first_success_step={first_success}")
            rr.log("log", rr.TextLog(msg, level="INFO" if success else "WARN"))
            print(msg)
    except KeyboardInterrupt:
        print("Interrupted.")
    print(f"Success: {n_success}/{args.num_episodes}")
    if args.rr == "serve":
        print("Viewer server still running; Ctrl+C to exit.")
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
