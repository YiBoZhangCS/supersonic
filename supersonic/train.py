"""SuperMimic Table A.5, single-GPU. Collection and BPTT use upstream learners."""

import json
import math
import os
import signal
import subprocess
import time
from dataclasses import asdict
from hashlib import sha256

import torch
from supermimic.runners.supermimic_runner import Ratio, SuperMimicRunner

from .actuation import profile
from .asset import BODY30, SHA
from .ik import model
from .rapid import PROFILES, verify_pack
from .smoke import build, parser, update


class PaperRunner(SuperMimicRunner):
    def _step_and_store(self, actions, *args, **kwargs):
        # Table A.5: noise on physical actions only. Replay and last_action see the applied action.
        result = super()._step_and_store(
            actions + 0.1 * torch.randn_like(actions), *args, **kwargs
        )
        self.last_reward = result[1]
        return result


def optimizers(r):
    p = r.policy_learner
    return [
        r.world_model_learner.optimizers[0],
        p.actor_optimizers[0],
        p.critic_optimizers[0],
    ]


def paper_adam(r):
    # Upstream's public commit mixes Muon and Adam. The paper uses Adam for all tensors.
    p = r.policy_learner

    def adam(module, beta=0.999):
        return torch.optim.Adam(
            module.parameters(),
            lr=torch.tensor(0.0002, device=r.device),
            betas=(0.9, beta),
            capturable=True,
            fused=True,
        )

    r.world_model_learner.optimizers[:] = [adam(r._dynamics)]
    p.actor_optimizers[:] = [adam(p.actor, 0.95)]
    p.critic_optimizers[:] = [adam(p.critic)]


def tensors(r):
    e = r.env.unwrapped
    d = e.sim.data
    c = r.motion_cmd
    a = e.action_manager
    items = {
        "history": r._sim_history,
        "episode": e.episode_length_buf,
        "bias": c.robot.data.encoder_bias,
    }
    for obj, keys, prefix in [
        (d, "qpos qvel qacc_warmstart ctrl time", "sim"),
        (c, "time_steps time_left command_counter _external_probs", "cmd"),
        (a, "action prev_action prev_prev_action", "actions"),
        (
            r._sampler,
            "value count effort _frames _rewards _terminated _clip_end _timed_out",
            "rsi",
        ),
    ]:
        for k in keys.split():
            items[prefix + "." + k] = getattr(obj, k)
    for name in e.sim.expanded_fields:
        items["model." + name] = getattr(e.sim.model, name)
    return items


def save(r, out, step, identity, ratio):
    e = r.env.unwrapped
    b = r.replay_buffer
    state = dict(
        identity=identity,
        step=step,
        ratio=ratio._prev,
        wm=r._wm.bundle(),
        actor=r.policy_learner.actor.state_dict(),
        critic=r.policy_learner.critic.state_dict(),
        optim=[o.state_dict() for o in optimizers(r)],
        replay=dict(b._storage.items()),
        slot=b._step,
        filled=b.num_transitions,
        sampling_step=r._sampler._step,
        states={k: v.detach().clone() for k, v in tensors(r).items()},
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(),
        env_step=e.common_step_counter,
        physics_step=e._sim_step_counter,
    )
    tmp = out / "resume.tmp"
    torch.save(state, tmp)
    os.replace(tmp, out / "resume.pt")
    torch.save(
        dict(step=step, identity=identity, actor=state["actor"]), out / "actor.tmp"
    )
    os.replace(out / "actor.tmp", out / f"actor-{step:06}.pt")


@torch.no_grad()
def resume(r, path, identity, ratio):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if state["identity"] != identity:
        raise ValueError("incompatible resume")
    r._wm.load_bundle(state["wm"])
    p = r.policy_learner
    p.actor.load_state_dict(state["actor"])
    p.critic.load_state_dict(state["critic"])
    for opt, values in zip(optimizers(r), state["optim"], strict=True):
        opt.load_state_dict(values)
        opt.param_groups[0]["lr"] = opt.param_groups[0]["lr"].to(r.device)
    b = r.replay_buffer
    for k, v in state["replay"].items():
        b._storage[k].copy_(v)
    b._step = state["slot"]
    b.num_transitions = state["filled"]
    r._sampler._step = state["sampling_step"]
    ratio._prev = state["ratio"]
    e = r.env.unwrapped
    e.common_step_counter = state["env_step"]
    e._sim_step_counter = state["physics_step"]
    with torch.inference_mode():
        for k, v in tensors(r).items():
            v.copy_(state["states"][k])
    c = r.motion_cmd
    c.set_time_steps(slice(None), c.time_steps.clone())
    e.sim.forward()
    c.update_relative_body_poses()
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"])
    return state["step"]


def run(args):
    meta = json.loads((args.motion / "manifest.json").read_text())
    if args.robot != "K2" or meta["diagnostic"] != args.diagnostic:
        raise ValueError("wrong data profile")
    if not args.diagnostic and (meta["train"] < 90000 or meta["hours"] < 170):
        raise ValueError("incomplete K2 motion corpus")
    if args.profile is None:
        args.profile = "full" if args.diagnostic else "rapid"
    budget, interval, decay = PROFILES[args.profile]
    rapid = args.profile == "rapid"
    if rapid:
        if verify_pack(args.motion) != meta:
            raise ValueError("unstable pack")
        if args.motion.resolve().name != "pack02":
            raise ValueError("expected pack02")
    if args.warm_actor and (not rapid or args.resume):
        raise ValueError("actor transfer requires a new rapid run")
    out = args.out
    out.mkdir(parents=True, exist_ok=args.resume)
    r = build(args, PaperRunner)
    r.cfg.max_iterations = budget
    paper_adam(r)
    e = r.env.unwrapped
    robot = e.scene["robot"]
    data = robot.data
    if tuple(robot.joint_names) != BODY30 or abs(e.step_dt - 0.02) > 1e-8:
        raise ValueError("joint order/clock")
    drives = profile(model(args.asset), args.calibration)
    limits = torch.tensor([v["effort"] for v in drives.values()], device=r.device)
    feet = [i for i, n in enumerate(robot.geom_names) if "_foot" in n]
    if len(feet) != 8:
        raise ValueError("missing foot points")
    identity = dict(
        data=meta,
        asset=SHA,
        drives=drives,
        seed=args.seed,
        sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        cfg=asdict(r.cfg),
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
    )
    identity = json.loads(json.dumps(identity, allow_nan=False))
    if args.calibration:
        identity["calibration_sha256"] = sha256(
            args.calibration.read_bytes()
        ).hexdigest()
    if rapid:
        identity.update(
            profile=args.profile, save_interval=interval, cosine_steps=decay
        )
        if args.warm_actor:
            ck = torch.load(args.warm_actor, weights_only=True, map_location="cpu")
            src = ck["identity"]
            if (
                src["asset"] != SHA
                or src["data"] != meta
                or ck.keys() != {"step", "identity", "actor"}
            ):
                raise ValueError("not a matching actor-only transfer")
            for key in (
                "history_length",
                "actor_obs",
                "representation",
                "slot_mix",
                "latent_dim",
                "actor_hidden_dims",
            ):
                if src["cfg"][key] != identity["cfg"][key]:
                    raise ValueError(key)
            r.policy_learner.actor.load_state_dict(ck["actor"], strict=True)
            identity["actor_transfer"] = dict(
                step=ck["step"],
                source=src["sha"],
                sha256=sha256(args.warm_actor.read_bytes()).hexdigest(),
            )
        elif args.resume:
            prior = json.loads((out / "config.json").read_text())
            if "actor_transfer" in prior:
                identity["actor_transfer"] = prior["actor_transfer"]
    if not args.resume:
        (out / "config.tmp").write_text(json.dumps(identity, indent=2))
        os.replace(out / "config.tmp", out / "config.json")
    r.env.reset()
    r._seed_sim_history()
    ratio = Ratio(0.4)
    start = resume(r, out / "resume.pt", identity, ratio) if args.resume else 0
    stop = start + 22 if args.diagnostic else r.cfg.max_iterations
    print(
        "begin",
        start,
        stop,
        "dt",
        e.step_dt,
        "frames",
        r.motion.time_step_total,
        flush=True,
    )
    if args.resume:
        metrics = out / "metrics.jsonl"
        if metrics.exists():
            old = metrics.read_bytes()
            keep = b"".join(
                line
                for line in old.splitlines(keepends=True)
                if line.endswith(b"\n") and json.loads(line)["step"] <= start
            )
            if old != keep:
                (out / f"metrics-before-resume-{time.time_ns()}.jsonl").write_bytes(old)
                (out / "metrics.tmp").write_bytes(keep)
                os.replace(out / "metrics.tmp", metrics)
        if (out / "paused.json").exists():
            (out / "paused.json").rename(out / f"paused-{time.time_ns()}.json")
    stopping = []

    def pause(signum, frame):
        stopping.append(signum)

    signal.signal(signal.SIGINT, pause)
    signal.signal(signal.SIGTERM, pause)
    then = time.monotonic()
    last = start
    logs = {}
    window = []
    for step in range(start, stop):
        r.step()
        lr = 0.0002 * (0.03 + 0.97 * (1 + math.cos(math.pi * min(step / decay, 1))) / 2)
        if ratio(step) and r.replay_buffer.num_transitions >= 8:
            for opt in optimizers(r):
                opt.param_groups[0]["lr"].fill_(lr)
            logs = update(r)
        with torch.no_grad():
            touch = data.geom_pos_w[:, feet, 2] < 0.008
            slip = data.geom_lin_vel_w[:, feet, :2].norm(dim=-1)
            window.append(
                torch.stack(
                    [
                        r.last_reward.mean(),
                        e.termination_manager.terminated.float().mean(),
                        r.motion_cmd.metrics["error_body_pos"].mean(),
                        (data.actuator_force.abs() >= 0.99 * limits).float().mean(),
                        (slip * touch).sum() / touch.sum().clamp_min(1),
                    ]
                )
            )
        it = step + 1
        if it % 100 == 0 or it in (1, 10, 20, 50, 250) or it == stop or stopping:
            physical = torch.stack(window).mean(0).tolist()
            window.clear()
            now = time.monotonic()
            row = dict(
                step=it,
                lr=lr,
                loss=float(logs["Loss/state"]) if logs else None,
                physical_step_reward=physical[0],
                termination_rate=physical[1],
                body_error_m=physical[2],
                torque_limit_fraction=physical[3],
                near_floor_slip_m_s=physical[4],
                env_steps_s=(it - last) * r.env.num_envs / (now - then),
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                **{k: float(v) for k, v in logs.items()},
            )
            text = json.dumps(row, allow_nan=False)
            print(text, flush=True)
            with (out / "metrics.jsonl").open("a") as f:
                f.write(text + "\n")
            r.logger.ep_extras.clear()
            last = it
            then = now
        if it % interval == 0 or it == stop or (not rapid and it == 500) or stopping:
            save(r, out, it, identity, ratio)
            if rapid and it % interval == 0:
                # Immutable link survives the next atomic resume.pt replacement.
                os.link(out / "resume.pt", out / f"resume-{it:06}.pt")
            if stopping and it < stop:
                (out / "paused.json").write_text(
                    json.dumps(dict(step=it, signal=stopping[0]))
                )
                break
    r.env.close()


if __name__ == "__main__":
    p = parser()
    p.set_defaults(formal=True)
    from pathlib import Path

    p.add_argument(
        "--profile",
        choices=PROFILES,
        help="default: rapid; 320k requires explicit full",
    )
    p.add_argument("--warm-actor", type=Path)
    p.add_argument("--diagnostic", action="store_true")
    p.add_argument("--resume", action="store_true")
    run(p.parse_args())
