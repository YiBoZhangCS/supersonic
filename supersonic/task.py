"""K2 仅替换官方 GenCoord 的机器人绑定，保留观测和奖励。"""

import mujoco as mj
from mjlab.actuator import DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task
from supermimic.tasks.env_cfgs import gencoord_env_cfg
from .asset import xml, BODY30, REST, SIDES
from .actuation import profile


def register(path, calibration=None):
    text = xml(path)
    drives = profile(mj.MjModel.from_xml_string(text), calibration)

    def make(play):
        c = gencoord_env_cfg(play=play)
        acts = tuple(
            DcMotorActuatorCfg(
                target_names_expr=(name,),
                stiffness=j["kp"],
                damping=j["kd"],
                effort_limit=j["effort"],
                saturation_effort=j["stall"],
                velocity_limit=j["velocity"],
                armature=j["armature"],
            )
            for name, j in drives.items()
        )
        c.scene.entities["robot"] = EntityCfg(
            spec_fn=lambda: mj.MjSpec.from_string(text),
            init_state=EntityCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.956),
                joint_pos=dict(zip(BODY30, REST.tolist(), strict=True)),
            ),
            articulation=EntityArticulationInfoCfg(
                actuators=acts, soft_joint_pos_limit_factor=0.9
            ),
        )
        c.scene.sensors = ()
        c.actions["joint_pos"].scale = {n: float(j["scale"]) for n, j in drives.items()}
        cmd = c.commands["motion"]
        cmd.anchor_body_name = "Body"
        cmd.body_names = (
            "Body",
            *[
                s + "_" + j
                for s in SIDES
                for j in ["hip_roll", "knee_pitch", "ankle_roll"]
            ],
            "waist_yaw",
            "head_pitch",
            *[
                s + "_" + j
                for s in SIDES
                for j in ["shoulder_roll", "elbow_pitch", "wrist_yaw"]
            ],
        )
        c.events["foot_friction"].params[
            "asset_cfg"
        ].geom_names = r"^(left|right)_foot[1-4]_collision$"
        c.events["base_com"].params["asset_cfg"].body_names = ("waist_yaw",)
        c.viewer.body_name = "Body"
        c.sim.nconmax = 96
        c.sim.njmax = 512
        c.sim.mujoco.iterations = 30
        c.sim.mujoco.ls_iterations = 50
        return c

    register_mjlab_task(
        task_id="SuperMimic-GenCoord-K2",
        env_cfg=make(False),
        play_env_cfg=make(True),
        rl_cfg=load_rl_cfg("Mjlab-Tracking-Flat-Unitree-G1"),
    )
