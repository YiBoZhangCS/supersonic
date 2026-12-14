"""Score native MuJoCo rollouts with the K2 mjlab reward terms, without resimulation."""

from types import SimpleNamespace
import numpy as np
import torch
from mjlab.entity.data import compute_velocity_from_cvel
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand
from mjlab.utils.forward_kinematics import ForwardKinematics

from .asset import BODY30
from .motion import FIELDS
from .task import register


class _CommandBatch:
    """Read-only motion-command inputs for the upstream tracking reward functions."""

    yaw_offset_quat_w = MotionCommand.yaw_offset_quat_w
    to_robot_heading = MotionCommand.to_robot_heading

    def __init__(self, cfg, target, before, pos, quat, vel):
        self.cfg = cfg
        self.body_pos_w, self.body_quat_w, self.body_lin_vel_w, self.body_ang_vel_w = (
            target
        )
        self.anchor_pos_w = self.body_pos_w[:, 0]
        self.anchor_quat_w = self.body_quat_w[:, 0]
        # mjlab caches relative targets when issuing the command, before env.step().
        self.robot_anchor_pos_w = before[:, :3]
        self.robot_anchor_quat_w = before[:, 3:7]
        MotionCommand.update_relative_body_poses(self)
        # Its velocity terms use the heading at reward time instead of the cached yaw.
        self.robot_body_pos_w = pos
        self.robot_body_quat_w = quat
        self.robot_anchor_pos_w = pos[:, 0]
        self.robot_anchor_quat_w = quat[:, 0]
        self.robot_body_lin_vel_w, self.robot_body_ang_vel_w = vel.split(3, dim=-1)

    def get_term(self, name):
        if name != "motion":
            raise ValueError(name)
        return self


def normalized_return(rewards, reference_frames, max_step):
    """N sampled states allow N-1 transitions, including the one ending a fall."""
    length = reference_frames - 1
    if (
        not 0 < len(rewards) <= length
        or max_step <= 0
        or not torch.isfinite(rewards).all()
    ):
        raise ValueError("invalid reward sequence")
    total = rewards.double().sum().item()
    ceiling = length * max_step
    if total > ceiling + 1e-6:
        raise ValueError("physical reward above ceiling")
    return dict(
        physical_reward_sum=total,
        reward_ceiling=ceiling,
        normalized_physical_return=total / ceiling,
        scored_steps=len(rewards),
    )


class PhysicalReturn:
    def __init__(self, asset, model):
        register(asset)
        cfg = load_env_cfg("SuperMimic-GenCoord-K2")
        self.command = cfg.commands["motion"]
        self.dt = cfg.decimation * cfg.sim.mujoco.timestep
        if (
            self.command.body_names[0] != "Body"
            or model.body("Body").id != 1
            or cfg.decimation != 4
            or self.dt != 0.02
            or model.opt.timestep != cfg.sim.mujoco.timestep
            or not cfg.scale_rewards_by_dt
        ):
            raise ValueError("K2 clock/anchor mismatch")
        self.ids = np.array([model.body(n).id for n in self.command.body_names])
        self.fk = ForwardKinematics(
            model,
            torch.arange(1, model.nbody),
            torch.as_tensor(model.jnt_qposadr[1:]),
            torch.as_tensor(self.ids - 1),
        )
        if tuple(self.fk.joint_names) != BODY30 or not model.jnt_limited[1:].all():
            raise ValueError("K2 joint contract")
        limits = torch.tensor(model.jnt_range[1:], dtype=torch.float32)
        center = limits.mean(dim=1, keepdim=True)
        factor = cfg.scene.entities["robot"].articulation.soft_joint_pos_limit_factor
        self.limits = center + factor * (limits - center)
        self.terms = cfg.rewards
        self.ceiling = self.dt * sum(max(0, t.weight) for t in self.terms.values())
        self.reset()

    def reset(self):
        self.steps = []

    def observe(self, d, action):
        # Snapshot immediately after the 4th mj_step, BEFORE mj_forward, as in mjlab.
        # Body fields still describe the last substep's input; joint qpos is integrated.
        self.steps.append(
            (
                d.xpos[self.ids],
                d.xquat[self.ids],
                d.cvel[self.ids],
                d.subtree_com[1].copy(),
                d.qpos[7:].copy(),
                action.copy(),
            )
        )

    @torch.no_grad()
    def score(self, motion, trace):
        n = len(self.steps)
        if not n or n != len(trace) - 1:
            raise ValueError("lost a control transition")
        pos, quat, cvel, com, joints, action = [
            torch.tensor(np.stack(a), dtype=torch.float32)
            for a in zip(*self.steps, strict=True)
        ]
        vel = compute_velocity_from_cvel(pos, com[:, None], cvel)
        fields = {
            k: torch.as_tensor(motion[k][:n], dtype=torch.float32) for k in FIELDS
        }
        target = self.fk(
            fields["root_pos_w"],
            fields["root_quat_w"],
            fields["joint_pos"],
            fields["root_lin_vel_w"],
            fields["root_ang_vel_w"],
            fields["joint_vel"],
        )
        before = torch.as_tensor(trace[:-1, :7], dtype=torch.float32)
        batch = _CommandBatch(self.command, target, before, pos, quat, vel)
        data = SimpleNamespace(
            joint_pos=joints, soft_joint_pos_limits=self.limits.expand(n, -1, -1)
        )
        actions = SimpleNamespace(
            action=action,
            prev_action=torch.cat([torch.zeros_like(action[:1]), action[:-1]]),
        )
        env = SimpleNamespace(
            command_manager=batch,
            scene={"robot": SimpleNamespace(data=data)},
            action_manager=actions,
        )
        terms = {
            k: t.func(env, **t.params) * t.weight * self.dt
            for k, t in self.terms.items()
            if t.weight
        }
        if any(v.shape != (n,) for v in terms.values()):
            raise ValueError("invalid physical reward shape")
        rewards = sum(terms.values())
        result = normalized_return(rewards, len(motion["joint_pos"]), self.ceiling)
        result["reward_terms"] = {k: v.double().sum().item() for k, v in terms.items()}
        return result
