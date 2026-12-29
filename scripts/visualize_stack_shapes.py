"""Rerun visualization of the Stack Shape context: exact conversion and SuperDec side by side.

Usage (.venv, not .venv-mjw):
    python scripts/visualize_stack_shapes.py --rr serve
    python scripts/visualize_stack_shapes.py --rr save --rr_path logs/stack_shapes.rrd
"""

import argparse
import re
from pathlib import Path

import h5py
import mujoco
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import torch

from rl_lab import superquadrics as sqm
from rl_lab.geometry import matrix_to_quat
from rl_lab.mimic.shapes import body_tokens, exact_shape_context, superdec_shape_context

DATA_ROOT = Path.home() / "data"
ROBOSUITE_ASSETS = DATA_ROOT / "robosuite-1.4.1/robosuite/models/assets"
DEMO_FILE = DATA_ROOT / "mimicgen/source/stack.hdf5"


def wxyz_to_xyzw(q):
    return np.asarray(q)[..., [1, 2, 3, 0]]


def load_stack_model(demo="demo_0"):
    with h5py.File(DEMO_FILE, "r") as f:
        xml = f["data"][demo].attrs["model_file"]
    xml = re.sub(r'file="[^"]*/robosuite/models/assets/', f'file="{ROBOSUITE_ASSETS}/', xml)
    return mujoco.MjModel.from_xml_string(xml)


def log_tokens(entity, tokens, color, label=""):
    sq = sqm.unpack(tokens)
    real = sqm.real_mask(tokens).numpy()
    quats = wxyz_to_xyzw(matrix_to_quat(sq.rotation).numpy())
    centers = sq.translation.numpy()
    half_sizes = sq.scale.numpy()
    if real.any():
        rr.log(f"{entity}/real", rr.Ellipsoids3D(
            centers=centers[real], half_sizes=half_sizes[real], quaternions=quats[real],
            colors=color, fill_mode="Solid",
            labels=[f"{label} real"] if label else None,
        ))
    if (~real).any():
        rr.log(f"{entity}/ghost", rr.Ellipsoids3D(
            centers=centers[~real], half_sizes=half_sizes[~real], quaternions=quats[~real],
            colors=(150, 150, 150, 80), fill_mode="MajorWireframe",
            labels=[f"{label} ghost"] if label else None,
        ))


def log_box(entity, half_sizes, pos, color):
    rr.log(entity, rr.Boxes3D(
        centers=[pos], half_sizes=[half_sizes], colors=color,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo", default="demo_0")
    parser.add_argument("--rr", default="serve", choices=["spawn", "serve", "connect", "save"])
    parser.add_argument("--rr_path", default="logs/stack_shapes.rrd")
    parser.add_argument("--web_port", type=int, default=9090)
    parser.add_argument("--grpc_port", type=int, default=9876)
    args = parser.parse_args()

    model = load_stack_model(args.demo)

    # Find the two cube bodies
    cube_bodies = []
    for i in range(model.njnt):
        if model.jnt_type[i] == 0:
            bid = model.jnt_bodyid[i]
            name = model.body(bid).name
            qposadr = model.jnt_qposadr[i]
            cube_bodies.append((name, bid, qposadr))
    print(f"Free-joint bodies: {[name for name, _, _ in cube_bodies]}")

    # Read initial poses from the demo
    with h5py.File(DEMO_FILE, "r") as f:
        states = f["data"][args.demo]["states"][:]
    qpos0 = states[0, 1:1 + model.nq]

    # Compute shape contexts
    exact_ctxs = {}
    for name, bid, _ in cube_bodies:
        exact_ctxs[name] = exact_shape_context(model, bid)
        print(f"{name}: {exact_ctxs[name].tokens.shape[0]} exact tokens, "
              f"frame_origin={exact_ctxs[name].frame_origin}")

    superdec_ctxs = {}
    if sqm.SUPERDEC_CKPT.exists() and torch.cuda.is_available():
        print("Loading SuperDec...")
        sd_model = sqm.load_superdec("cuda")
        for name, bid, _ in cube_bodies:
            superdec_ctxs[name] = superdec_shape_context(model, bid, sd_model, "cuda")
            n_real = int(sqm.real_mask(torch.as_tensor(superdec_ctxs[name].tokens)).sum())
            print(f"{name}: {superdec_ctxs[name].tokens.shape[0]} SuperDec tokens "
                  f"({n_real} real, {superdec_ctxs[name].tokens.shape[0] - n_real} ghost)")
    else:
        print("SuperDec checkpoint or CUDA not available; showing exact only.")

    # --- Rerun ---
    views = [rrb.Spatial3DView(name="exact", origin="world/exact")]
    if superdec_ctxs:
        views.append(rrb.Spatial3DView(name="superdec", origin="world/superdec"))
    blueprint = rrb.Blueprint(rrb.Horizontal(*views), collapse_panels=True)
    rr.init("stack_shape_context", default_blueprint=blueprint)
    if args.rr == "spawn":
        rr.spawn(default_blueprint=blueprint)
    elif args.rr == "serve":
        from urllib.parse import quote
        uri = rr.serve_grpc(grpc_port=args.grpc_port, default_blueprint=blueprint)
        rr.serve_web_viewer(web_port=args.web_port, open_browser=False, connect_to=uri)
        url = quote(uri.replace("127.0.0.1", "localhost"), safe="")
        print(f"Web viewer: http://localhost:{args.web_port}/?url={url}")
    elif args.rr == "connect":
        rr.connect_grpc("rerun+http://127.0.0.1:9876/proxy", default_blueprint=blueprint)
    else:
        Path(args.rr_path).parent.mkdir(parents=True, exist_ok=True)
        rr.save(args.rr_path, default_blueprint=blueprint)

    for root in ("world/exact", "world/superdec"):
        rr.log(root, rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    # Table
    for root in ("world/exact", "world/superdec"):
        rr.log(f"{root}/table", rr.Boxes3D(
            centers=[[0, 0, 0.78]], half_sizes=[[0.4, 0.4, 0.015]],
            colors=(180, 160, 140, 100),
        ), static=True)

    # Object colours
    colors = [(80, 160, 255), (255, 120, 60)]

    for idx, (name, bid, qposadr) in enumerate(cube_bodies):
        pos = qpos0[qposadr:qposadr + 3]
        quat = qpos0[qposadr + 3:qposadr + 7]  # wxyz
        origin = exact_ctxs[name].frame_origin
        world_origin = pos + origin  # Object frame centre in world (body frame ≈ world at reset)

        # Exact: tokens in Object frame -> world
        exact_tokens = torch.as_tensor(exact_ctxs[name].tokens, dtype=torch.float32)
        sq = sqm.unpack(exact_tokens)
        world_tokens = exact_tokens.clone()
        world_tokens[..., sqm.TRANSLATION] = sq.translation + torch.as_tensor(world_origin, dtype=torch.float32)
        log_tokens(f"world/exact/{name}", world_tokens, colors[idx], label=name)

        # True box outline for reference
        half = model.geom_size[[g for g in range(model.ngeom)
                                if model.geom_bodyid[g] == bid and model.geom_contype[g] > 0][0]]
        log_box(f"world/exact/{name}/box", half, pos, (*colors[idx][:3], 40))

        # SuperDec
        if name in superdec_ctxs:
            sd_tokens = torch.as_tensor(superdec_ctxs[name].tokens, dtype=torch.float32)
            sd_world = sd_tokens.clone()
            sd_origin = superdec_ctxs[name].frame_origin
            sd_world_origin = pos + sd_origin
            sd_sq = sqm.unpack(sd_tokens)
            sd_world[..., sqm.TRANSLATION] = sd_sq.translation + torch.as_tensor(sd_world_origin, dtype=torch.float32)
            log_tokens(f"world/superdec/{name}", sd_world, colors[idx], label=name)
            log_box(f"world/superdec/{name}/box", half, pos, (*colors[idx][:3], 40))

    # Surface distance comparison
    if superdec_ctxs:
        print("\nSurface distance comparison (256 random test points per object):")
        g = torch.Generator().manual_seed(0)
        for name, bid, _ in cube_bodies:
            exact_t = torch.as_tensor(exact_ctxs[name].tokens, dtype=torch.float32)
            sd_t = torch.as_tensor(superdec_ctxs[name].tokens, dtype=torch.float32)
            pts = 0.04 * torch.randn(256, 3, generator=g)
            d_exact = sqm.surface_distance(pts, exact_t)
            d_sd = sqm.surface_distance(pts, sd_t)
            diff = (d_exact - d_sd).abs()
            print(f"  {name}: mean={1e3*diff.mean():.2f} mm, max={1e3*diff.max():.2f} mm")

    if args.rr == "serve":
        print("\nPress Ctrl+C to stop.")
        try:
            import signal
            signal.pause()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
