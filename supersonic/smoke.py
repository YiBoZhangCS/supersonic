"""真实 MuJoCo Warp 采集、WM/Actor/Critic 更新、重载和 ONNX 数值核验。"""

import argparse
import copy
import json
from pathlib import Path
import random
import numpy as np
import torch
import onnxruntime as ort
from supermimic.scripts.train import (
    TrainConfig,
    create_env,
    setup_device,
    SuperMimicRunner,
)
from supermimic.envs.world_model_env import sample_start
from supermimic.runners.exporter import _SingleEncoderOnnx, _export_onnx


def build(args, runner_cls=SuperMimicRunner):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = setup_device("cuda:0")
    if args.robot == "K2":
        from .task import register

        register(args.asset, args.calibration)
    task = f"SuperMimic-GenCoord-{args.robot}"
    c = TrainConfig.from_task(task)
    c.env.seed = args.seed
    c.env.commands["motion"].motion_file = str(args.motion.resolve())
    c.env.commands["motion"].sampling_mode = "external"
    r = c.runner
    r.actor_obs = "proprio"
    r.history_length = 10
    r.max_iterations = 320000
    if not args.formal:
        r.buffer_size = 64
        r.wm.batch_size = 64
        r.policy.batch_size = 64
    env = create_env(c.env, 4096 if args.formal else 64, device)
    return runner_cls(env, r, task, device=device)


def update(r):
    cfg, buf = r.cfg, r.replay_buffer
    wm = r.world_model_learner.update(
        buf.sample(cfg.wm.horizon, cfg.wm.batch_size) for _ in range(cfg.wm.num_batches)
    )
    policy = r.policy_learner.update(
        sample_start(buf, cfg.history_length, cfg.policy.batch_size)
        for _ in range(cfg.policy.num_batches)
    )
    return {**wm, **policy}


def check(r, out):
    r.env.reset()
    r._seed_sim_history()
    pol = r.policy_learner
    modules = {"wm": r._dynamics, "actor": pol.actor, "critic": pol.critic}
    initial = {
        k: [p.detach().clone() for p in m.parameters()] for k, m in modules.items()
    }
    for _ in range(24):
        r.step()
    print("physical steps:", r.replay_buffer.num_transitions, flush=True)
    logs = update(r)
    delta = {
        k: max(
            float((p - q).detach().abs().max())
            for p, q in zip(m.parameters(), initial[k], strict=True)
        )
        for k, m in modules.items()
    }
    if not all(np.isfinite(v) and v > 0 for v in delta.values()):
        raise RuntimeError(delta)
    state = {
        "wm": r._wm.bundle(),
        "actor": pol.actor.state_dict(),
        "critic": pol.critic.state_dict(),
        "task": r.task_id,
        "smoke": True,
    }
    torch.save(state, out / "smoke.pt")
    obs = r.env.get_observations()
    with torch.no_grad():
        full = obs["full_state"]
        td = r._build_sim_obs_td(
            r._representation.represent(full),
            r._representation.extract_aux_state(full),
            obs["actor"],
            r.motion_cmd.time_steps,
        )
        pred = pol.actor(td).clone()
        next(pol.actor.parameters()).zero_()
        saved = torch.load(out / "smoke.pt", map_location=r.device, weights_only=True)
        pol.actor.load_state_dict(saved["actor"])
        pol.critic.load_state_dict(saved["critic"])
        r._wm.load_bundle(saved["wm"])
        torch.testing.assert_close(pol.actor(td), pred, atol=0, rtol=0)
        widths = r._representation.proprio_term_widths(r._num_actions)
        model = _SingleEncoderOnnx(pol.actor, "motion", widths)
        x = torch.cat(
            [v.flatten(1) for v in td["history"].split(widths, dim=-1)]
            + [td["goal_motion"]],
            1,
        )[:1].cpu()
        path = str(out / "motion.onnx")
        _export_onnx(model, (x,), ["input"], ["actions"], path)
        y = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(
            None, {"input": x.numpy()}
        )[0]
        cpu_pred = copy.deepcopy(pol.actor).cpu().eval()(td[:1].cpu()).numpy()
        gpu_err = float(np.max(abs(y - pred[:1].cpu().numpy())))
        err = float(np.max(abs(y - cpu_pred)))
        np.testing.assert_allclose(y, cpu_pred, rtol=1e-4, atol=1e-5)
    report = dict(
        task=r.task_id,
        envs=r.env.num_envs,
        frames=r.replay_buffer.num_transitions,
        delta=delta,
        onnx_max_abs=err,
        onnx_vs_cuda_training_max_abs=gpu_err,
        logs={k: float(v.detach().mean()) for k, v in logs.items()},
        shapes={k: list(v.shape) for k, v in obs.items()},
    )
    text = json.dumps(report, indent=2, allow_nan=False)
    (out / "smoke.json").write_text(text)
    print(text)


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("robot", choices=["G1", "K2"])
    p.add_argument("motion", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=1213)
    p.add_argument("--asset", type=Path)
    p.add_argument("--calibration", type=Path)
    p.set_defaults(formal=False)
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    runner = build(args)
    try:
        check(runner, args.out)
    finally:
        runner.env.close()
