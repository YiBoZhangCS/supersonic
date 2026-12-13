"""从外部授权 MJCF 构建浮动基座；不复制网格或控制代码。"""

from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj

SHA = "01aa5a9053b420a3fb683798b1294b79443ad68268560922ae56d0c0f6a0c2df"
SIDES = ("left", "right")
LEG = "hip_roll hip_yaw hip_pitch knee_pitch ankle_pitch ankle_roll".split()
ARM = "shoulder_pitch shoulder_roll shoulder_yaw elbow_pitch elbow_yaw wrist_pitch wrist_yaw".split()
BODY30 = tuple(
    [s + "_" + j for s in SIDES for j in LEG]
    + ["waist_roll", "waist_yaw", "head_yaw", "head_pitch"]
    + [s + "_" + j for s in SIDES for j in ARM]
)
BODY28 = tuple(n for n in BODY30 if not n.startswith("head_"))
REST = np.array(
    [0.025, 0, -0.27, 0.52, -0.25, 0] * 2
    + [0] * 4
    + [-0.10, 0.17, 0, 0.36, 0, 0, 0] * 2
)


def vec(a):
    return " ".join(map(str, a))


def source(path):
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != SHA:
        raise ValueError("unexpected asset hash; re-audit")
    return ET.fromstring(data)


def xml(path, *, visual=False, floor=False):
    src = source(path)
    root = ET.Element("mujoco", model="K2-Body30")
    ET.SubElement(
        root,
        "compiler",
        angle="radian",
        meshdir=str(Path(path).resolve().parent / "meshes"),
        fusestatic="false",
    )
    if floor:
        ET.SubElement(root, "option", timestep="0.005", integrator="implicitfast")
    if visual:
        assets = ET.SubElement(root, "asset")
        for mesh in src.findall("asset/mesh"):
            assets.append(mesh)
    world = ET.SubElement(root, "worldbody")
    if floor:
        ET.SubElement(
            world,
            "geom",
            type="plane",
            name="floor",
            size="0 0 .1",
            friction="1 .005 .0001",
        )
    base = src.find("worldbody/body[@name='Body']")
    world.append(base)
    base.find("freejoint").set("name", "root")
    base.remove(base.find("camera"))
    fingers = []
    for body in base.iter("body"):
        n = body.get("name")
        finger = "finger" in n or "thumb" in n
        if finger:
            j = body.find("joint")
            if float(j.get("ref", "0")) != 0:
                raise ValueError(n)
            fingers.append(j.get("name"))
            body.remove(j)
        for i, g in enumerate(body.findall("geom")):
            if g.get("mesh"):
                if not visual:
                    body.remove(g)
                    continue
                color = (
                    ".15 .19 .26 1" if n.endswith(("roll", "yaw")) else ".78 .83 .87 1"
                )
                mesh = g.get("mesh")
                g.attrib.clear()
                g.attrib.update(
                    type="mesh",
                    mesh=mesh,
                    contype="0",
                    conaffinity="0",
                    group="2",
                    rgba=color,
                )
            elif n.endswith("ankle_roll"):
                g.attrib.pop("material", None)
                g.attrib.update(
                    name=f"{n.split('_')[0]}_foot{i}_collision",
                    group="3",
                    priority="1",
                    condim="3",
                    friction="1 .005 .0001",
                )
            else:
                raise ValueError((n, g.attrib))

        def shape(kind, size, **kwargs):
            ET.SubElement(
                body,
                "geom",
                name=n + "_collision",
                type=kind,
                size=size,
                group="3",
                contype="1",
                conaffinity="1",
                condim="1",
                **kwargs,
            )

        if finger:
            child = body.find("body")
            end = (
                np.fromstring(child.get("pos"), sep=" ")
                if child is not None
                else 2 * np.fromstring(body.find("inertial").get("pos"), sep=" ")
            )
            shape("capsule", ".009", fromto=vec(np.r_[0.12 * end, 0.9 * end]))
        elif n == "Body":
            shape("box", ".088 .10 .060", pos="-.04 0 -.035")
        elif n == "waist_yaw":
            shape("box", ".108 .126 .162", pos="-.019 0 .218")
        elif n == "head_pitch":
            shape("sphere", ".096", pos="0 0 .085")
        elif n.endswith("wrist_yaw"):
            shape("box", ".045 .022 .067", pos="0 0 -.077")
        elif n.endswith("hip_pitch"):
            shape("capsule", ".075", fromto="0 0 -.105 0 0 -.308")
        elif n.endswith("knee_pitch"):
            shape("capsule", ".055", fromto="0 0 -.04 0 0 -.325")
        elif n.endswith("shoulder_yaw"):
            shape("capsule", ".049", fromto="0 0 .075 0 0 -.145")
        elif n.endswith("elbow_yaw"):
            shape("capsule", ".038", fromto="0 0 .020 0 0 -.117")
    if len(fingers) != 22 or tuple(j.get("name") for j in base.iter("joint")) != BODY30:
        raise ValueError("unexpected Sim52")
    sensors = ET.SubElement(root, "sensor")
    for kind, key in [
        ("gyro", "ang_vel"),
        ("velocimeter", "lin_vel"),
        ("accelerometer", "lin_acc"),
    ]:
        ET.SubElement(sensors, kind, name="imu_" + key, site="imu")
    return ET.tostring(root, encoding="unicode")


def audit(path):
    src = source(path)
    urdf = ET.parse(Path(path).with_suffix(".urdf"))
    m = mj.MjModel.from_xml_string(xml(path, floor=True))
    d = mj.MjData(m)
    d.qpos[7:] = REST
    mj.mj_forward(m, d)
    if (m.nq, m.nv, m.nbody) != (37, 36, 54) or not np.all(m.body_inertia[1:] > 0):
        raise ValueError("invalid rigid bodies")
    actuators = {a.get("name"): a.get("joint") for a in src.find("actuator")}
    bad = [
        s.get("name")
        for s in src.find("sensor")
        if s.get("actuator")
        and not s.get("name").startswith(actuators[s.get("actuator")] + "_")
    ]
    mismatches = {}
    for n in BODY30:
        j = urdf.find(f"joint[@name='{n}']")
        if j is None:
            mismatches[n] = "missing"
            continue
        axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
        bound = [float(j.find("limit").get(k)) for k in ["lower", "upper"]]
        if not np.allclose(axis, m.joint(n).axis, atol=0.001) or not np.allclose(
            m.joint(n).range, bound, atol=0.01
        ):
            mismatches[n] = [axis.tolist(), bound]
    return dict(
        xml_sha256=SHA,
        urdf_mass=sum(
            float(v.get("value")) for v in urdf.findall("link/inertial/mass")
        ),
        mjcf_mass=float(m.body_mass.sum()),
        urdf_axis_or_limit_diff=mismatches,
        bad_legacy_sensors=bad,
        original_drives=len(actuators),
        mass_min=float(m.body_mass[1:].min()),
        min_principal_inertia=float(m.body_inertia[1:].min()),
        collision_geoms=m.ngeom - 1,
        rest_contacts=d.ncon,
    )
