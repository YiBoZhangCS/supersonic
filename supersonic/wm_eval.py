"""CPU-only, paired autoregressive WM diagnostics on a single frozen training replay."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import torch


def window_indices(ended, slot, filled, horizon, seed):
    """One uniform valid start per environment. The final state may itself be terminal."""
    envs, size = ended.shape
    if not 0 < horizon < filled <= size or not 0 <= slot < size:
        raise ValueError("invalid replay extent")
    if filled < size and slot != filled:
        raise ValueError("invalid warmup cursor")
    order = (torch.arange(filled) + (slot if filled == size else 0)) % size
    # A done stored at s[t] invalidates the transition to s[t+1], not s[t].
    count = torch.nn.functional.pad(ended[:, order].long().cumsum(1), (1, 0))
    valid = count[:, horizon:-1] == count[:, : -horizon - 1]
    if not valid.any(1).all():
        raise ValueError("at least one environment has no continuous window")
    gen = torch.Generator().manual_seed(seed)
    start = torch.multinomial(valid.float(), 1, generator=gen)
    return torch.arange(envs)[:, None], order[start + torch.arange(horizon + 1)]


def sample(ck, seed, horizon):
    replay = ck["replay"]
    ended = replay["terminated"] | replay["truncated"]
    env, idx = window_indices(ended, ck["slot"], ck["filled"], horizon, seed)
    if not (replay["motion_time"][env, idx].diff() == 1).all():
        raise ValueError("motion discontinuity")
    actions = replay["action"][env, idx]
    if not torch.equal(actions[:, :-1], replay["prev_action"][env, idx[:, 1:]]):
        raise ValueError("action/state offset")
    ctx = replay["sim_ctx"][env, idx]
    if not torch.equal(ctx, ctx[:, :1].expand_as(ctx)):
        raise ValueError("simulation context changed within a window")
    states = replay["state"][env, idx]
    digest = hashlib.sha256()
    for t in (idx, states, actions[:, :-1], ctx[:, 0]):
        digest.update(t.contiguous().numpy().tobytes())
    return states, actions, ctx[:, 0], digest.hexdigest()


def evaluate(bundle, identity, batch):
    from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
    from supermimic.models import Dynamics
    from supermimic.representations import create_representation
    from .asset import BODY30, REST, SHA

    states, actions, context, _ = batch
    cfg = identity["cfg"]
    if identity["asset"] != SHA or cfg["representation"] != "gencoord":
        raise ValueError("expected K2 GenCoord")
    weights = bundle["dynamics"]
    rest = torch.as_tensor(REST, dtype=torch.float32)
    scale = torch.tensor([identity["drives"][j]["scale"] for j in BODY30])
    torch.testing.assert_close(weights["action_scale"], scale[None])
    torch.testing.assert_close(weights["action_offset"], rest[None])
    rep = create_representation("gencoord", 73, 30, 0.02, 4, rest, cfg["actor_obs"])
    net = Dynamics(
        rep,
        30,
        context.shape[-1],
        scale[None],
        rest[None],
        tuple(cfg["dynamics_hidden_dims"]),
    )
    net.load_state_dict(weights, strict=True)
    net.eval()
    learner = WorldModelLearner(net, rep, WorldModelLearnerCfg(**cfg["wm"]))
    truth = rep.represent(states)
    aux = rep.extract_aux_state(states)
    # Upstream consumes the first H actions of H+1 stored states, never the last action.
    pred, pose = learner._rollout(truth[:, 0], actions, aux[:, 0], context)
    if pred.shape != truth[:, 1:].shape or not torch.isfinite(pred).all():
        raise ValueError("invalid autoregressive rollout")
    by_step = []
    for i in range(pred.shape[1]):
        target = aux[:, i + 1]
        loss, mse = learner._compute_losses(
            pred[:, i], pose[:, i], truth[:, i + 1], target
        )
        groups = dict(zip(rep.LOSS_WEIGHT_CONFIG, mse.tolist(), strict=True))
        # Relative angle is invariant under the quaternion double cover.
        q = pose[:, i, 3:].double()
        ref = target[:, 3:].double()
        cosine = torch.nn.functional.cosine_similarity(q, ref).abs().clamp_max(1)
        by_step.append(
            dict(
                horizon=i + 1,
                state_loss=loss.item(),
                root_distance_rms_m=(3 * groups["root_pos"]) ** 0.5,
                root_angle_rms_rad=(2 * cosine.acos()).square().mean().sqrt().item(),
                joint_pos_rmse_rad=groups["joint_pos"] ** 0.5,
                joint_vel_rmse_rad_s=groups["joint_vel"] ** 0.5,
            )
        )
    n = cfg["wm"]["horizon"] - 1
    supervised, _ = learner._compute_losses(
        pred[:, :n], pose[:, :n], truth[:, 1 : n + 1], aux[:, 1 : n + 1]
    )
    mean = sum(r["state_loss"] for r in by_step[:n]) / n
    torch.testing.assert_close(supervised, torch.tensor(mean), rtol=1e-5, atol=1e-8)
    return dict(
        supervised_transitions=n, supervised_loss=supervised.item(), by_step=by_step
    )


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


@torch.no_grad()
def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    replay = load(args.replay)
    identity = replay["identity"]
    horizon = identity["cfg"]["policy"]["horizon"]
    if (
        identity["data"]["diagnostic"]
        or horizon != 32
        or identity["cfg"]["wm"]["horizon"] != 8
    ):
        raise ValueError("expected formal 8-frame / 32-step configuration")
    batch = sample(replay, args.seed, horizon)
    report = dict(
        protocol="training_replay_open_loop_fp32",
        replay_step=replay["step"],
        train_sha=identity["sha"],
        data_sha256=identity["data"]["sha256"],
        eval_sha=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        torch=str(torch.__version__),
        seed=args.seed,
        windows=len(batch[0]),
        sample_sha256=batch[-1],
        models={},
    )
    for path in args.models:
        ck = load(path)
        step = str(ck["step"])
        if ck["identity"] != identity or step in report["models"]:
            raise ValueError("incompatible or repeated model")
        for key, v in replay["wm"]["sim_context"].items():
            torch.testing.assert_close(ck["wm"]["sim_context"][key], v, rtol=0, atol=0)
        result = evaluate(ck["wm"], identity, batch)
        report["models"][step] = result
        print(step, result["supervised_loss"], flush=True)
    text = json.dumps(report, indent=2, allow_nan=False)
    with args.out.open("x") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replay", type=Path)
    p.add_argument("models", nargs="+", type=Path)
    p.add_argument("--seed", type=int, default=1213)
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args())
