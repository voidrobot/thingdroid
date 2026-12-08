#!/usr/bin/env python3
"""Deterministically convert Allegro Hand V6 Force Right URDF to MuJoCo MJCF.

Pipeline:
1. Rewrite ROS 2 `package://` mesh URIs and unify `.dae` visual references to `.STL`.
2. Load through MuJoCo's URDF compiler with `fusestatic="true"` to merge all 18 fixed
   tactile pad links into their 21 parent bodies using exact Steiner parallel-axis inertia.
3. Inject `<freejoint name="base_freejoint"/>`, `<site name="imu"/>`, 5 fingertip sites
   (`thumb_tip`..`pinky_tip`), and IMU sensors.
4. Dualize geometry: keep STL meshes as visual-only (`group="2"`) and generate clean
   primitive collision geoms (`group="3"`) including named fingertip spheres
   (`thumb_tip_collision`..`pinky_tip_collision`) for fast GPU MuJoCo Warp simulation.
5. Exclude parent-child contact pairs and emit `thingdroid_right.xml` + `scene.xml`.
"""

from __future__ import annotations

import argparse
import math
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import trimesh

COLLADA_NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}


@dataclass(frozen=True)
class DaeMaterial:
    """Material appearance extracted from a COLLADA (.dae) effect."""

    name: str
    rgba: tuple[float, float, float, float]
    specular: float
    shininess: float

DEFAULT_URDF = Path(
    "references/allegro_hand_v6/allegro_hand_v6_description/urdf/allegro_hand_v6_f_right.urdf"
)
DEFAULT_MESH_DIR = Path(
    "references/allegro_hand_v6/allegro_hand_v6_description/meshes/v6_f/right"
)
DEFAULT_OUT_DIR = Path(
    "thingdroid/thingdroid_rl/src/thingdroid_rl/robot/allegro_v6"
)

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
TIP_SPHERE_RADIUS = 0.011  # 11 mm sphere matching Finger0*_Link05 fingertip pad


def _rpy_to_matrix(rpy: tuple[float, float, float]) -> np.ndarray:
    """Convert URDF XYZ fixed-axis RPY angles [rad] to a 3x3 rotation matrix."""
    r, p, y = rpy
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def _parse_xyz(text: str) -> np.ndarray:
    return np.array([float(v) for v in text.split()], dtype=np.float64)


def _extract_dae_materials_and_submeshes(
    mesh_dir: Path,
    assets_dir: Path,
    mesh_stems: set[str],
) -> tuple[dict[str, DaeMaterial], dict[str, list[tuple[str, str]]]]:
    """Parse COLLADA (.dae) materials and split multi-material meshes into per-material STLs.

    Single-material meshes keep their original `<stem>.STL` file and only receive a material
    binding. Multi-material meshes are split into `<stem>__<material>.STL` sub-meshes so MuJoCo
    renders every material region with its original COLLADA diffuse/specular/shininess values.
    """
    materials: dict[str, DaeMaterial] = {}
    mesh_subparts: dict[str, list[tuple[str, str]]] = {}

    for stem in sorted(mesh_stems):
        dae_path = mesh_dir / f"{stem}.dae"
        if not dae_path.exists():
            continue
        root = ET.parse(dae_path).getroot()

        # Map effect_id -> (rgba, specular, shininess)
        effects: dict[str, tuple[tuple[float, float, float, float], float, float]] = {}
        for eff in root.findall(".//c:library_effects/c:effect", COLLADA_NS):
            eid = eff.attrib["id"]
            diff_el = eff.find(".//c:diffuse/c:color", COLLADA_NS)
            spec_el = eff.find(".//c:specular/c:color", COLLADA_NS)
            shin_el = eff.find(".//c:shininess/c:float", COLLADA_NS)
            diff_vals = [float(v) for v in diff_el.text.split()] if diff_el is not None else [0.8, 0.8, 0.8, 1.0]
            if len(diff_vals) == 3:
                diff_vals.append(1.0)
            rgba = (diff_vals[0], diff_vals[1], diff_vals[2], diff_vals[3])
            if spec_el is not None:
                spec_rgb = [float(v) for v in spec_el.text.split()[:3]]
                specular = float(np.clip(np.mean(spec_rgb), 0.0, 1.0))
            else:
                specular = 0.2
            # COLLADA Phong shininess is in [0, 128]; MuJoCo normalizes shininess to [0, 1].
            shin_raw = float(shin_el.text.strip()) if shin_el is not None else 30.0
            shininess = float(np.clip(shin_raw / 128.0, 0.0, 1.0))
            effects[eid] = (rgba, specular, shininess)

        # Map material_id -> clean MuJoCo material name
        mat_id_to_name: dict[str, str] = {}
        for mat_el in root.findall(".//c:library_materials/c:material", COLLADA_NS):
            mid = mat_el.attrib["id"]
            inst_eff = mat_el.find("c:instance_effect", COLLADA_NS)
            if inst_eff is None:
                continue
            eid = inst_eff.attrib["url"].lstrip("#")
            if eid not in effects:
                continue
            short_name = mid.removesuffix("-material")
            mj_mat_name = f"allegro_{short_name}"
            mat_id_to_name[mid] = mj_mat_name
            if mj_mat_name not in materials:
                rgba, specular, shininess = effects[eid]
                materials[mj_mat_name] = DaeMaterial(
                    name=mj_mat_name,
                    rgba=rgba,
                    specular=specular,
                    shininess=shininess,
                )

        mesh_el = root.find(".//c:library_geometries/c:geometry/c:mesh", COLLADA_NS)
        if mesh_el is None:
            continue
        tris_list = mesh_el.findall("c:triangles", COLLADA_NS)
        if not tris_list:
            continue

        # Single-material DAE: reuse the existing `<stem>.STL` directly with material binding.
        if len(tris_list) == 1:
            mid = tris_list[0].attrib.get("material", "")
            mj_mat_name = mat_id_to_name.get(mid)
            if mj_mat_name is not None:
                mesh_subparts[stem] = [(stem, mj_mat_name)]
            continue

        # Multi-material DAE: extract vertices and split triangles per material.
        vertices_el = mesh_el.find("c:vertices", COLLADA_NS)
        pos_input = vertices_el.find("c:input[@semantic='POSITION']", COLLADA_NS)
        pos_src_id = pos_input.attrib["source"].lstrip("#")
        pos_src = mesh_el.find(f"c:source[@id='{pos_src_id}']/c:float_array", COLLADA_NS)
        all_verts = np.fromstring(pos_src.text, sep=" ", dtype=np.float64).reshape(-1, 3)

        subparts: list[tuple[str, str]] = []
        for tris in tris_list:
            mid = tris.attrib.get("material", "")
            mj_mat_name = mat_id_to_name.get(mid)
            if mj_mat_name is None:
                continue
            inputs = tris.findall("c:input", COLLADA_NS)
            stride = max(int(el.attrib["offset"]) for el in inputs) + 1
            vert_offset = next(
                int(el.attrib["offset"]) for el in inputs if el.attrib.get("semantic") == "VERTEX"
            )
            p_el = tris.find("c:p", COLLADA_NS)
            if p_el is None or not p_el.text:
                continue
            idx = np.fromstring(p_el.text, sep=" ", dtype=np.int64)
            v_idx = idx[vert_offset::stride].reshape(-1, 3)
            if len(v_idx) == 0:
                continue
            uniq_verts, inv = np.unique(v_idx, return_inverse=True)
            sub_mesh = trimesh.Trimesh(
                vertices=all_verts[uniq_verts],
                faces=inv.reshape(-1, 3),
                process=False,
            )
            short_mat = mj_mat_name.removeprefix("allegro_")
            sub_name = f"{stem}__{short_mat}"
            sub_mesh.export(assets_dir / f"{sub_name}.STL")
            subparts.append((sub_name, mj_mat_name))

        if subparts:
            mesh_subparts[stem] = subparts

    return materials, mesh_subparts


def _extract_urdf_metadata(urdf_path: Path) -> tuple[dict[str, str], dict[str, np.ndarray], list[tuple[str, str]]]:
    """Extract primary STL per active link, fingertip pad centers in distal frames, and parent-child pairs."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()

    link_stl: dict[str, str] = {}
    for link in root.findall("link"):
        name = link.attrib["name"]
        col_mesh = link.find("collision/geometry/mesh")
        if col_mesh is not None:
            link_stl[name] = Path(col_mesh.attrib["filename"]).name

    tip_centers: dict[str, np.ndarray] = {}
    parent_child_pairs: list[tuple[str, str]] = []
    for joint in root.findall("joint"):
        jtype = joint.attrib.get("type")
        parent = joint.find("parent").attrib["link"]
        child = joint.find("child").attrib["link"]
        if jtype == "revolute":
            parent_child_pairs.append((parent, child))
        elif jtype == "fixed" and child.endswith("_s3"):
            finger = child.removesuffix("_s3")
            origin = joint.find("origin")
            xyz = _parse_xyz(origin.attrib.get("xyz", "0 0 0"))
            rpy = tuple(float(v) for v in origin.attrib.get("rpy", "0 0 0").split())
            # Center of the fingertip pad mesh in distal link frame
            tip_centers[finger] = (xyz, _rpy_to_matrix(rpy), link_stl[child])

    return link_stl, tip_centers, parent_child_pairs


def _patch_urdf_for_mujoco(urdf_path: Path, assets_dir: Path, mesh_src_dir: Path) -> str:
    """Copy required STL meshes and return a MuJoCo-compatible URDF XML string."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(urdf_path)
    root = tree.getroot()

    copied: set[str] = set()
    for mesh_el in root.findall(".//mesh"):
        raw = mesh_el.attrib["filename"]
        stem = Path(raw).stem
        stl_name = f"{stem}.STL"
        src = mesh_src_dir / stl_name
        if not src.exists():
            raise FileNotFoundError(f"Missing STL mesh for {raw}: {src}")
        if stl_name not in copied:
            shutil.copy2(src, assets_dir / stl_name)
            copied.add(stl_name)
        mesh_el.attrib["filename"] = stl_name

    # Remove URDF collision tags so MuJoCo imports only visual meshes; we add clean primitive
    # collision geoms programmatically on the MjSpec below.
    for link in root.findall("link"):
        for col in list(link.findall("collision")):
            link.remove(col)

    # Inject MuJoCo compiler options: merge all 18 fixed tactile pad links into parent bodies
    mujoco_el = ET.Element("mujoco")
    ET.SubElement(
        mujoco_el,
        "compiler",
        {
            "meshdir": "assets",
            "fusestatic": "true",
            "balanceinertia": "true",
            "discardvisual": "false",
            "strippath": "true",
        },
    )
    root.insert(0, mujoco_el)
    return ET.tostring(root, encoding="unicode")


def _compute_mesh_box(stl_path: Path, shrink: float = 0.001) -> tuple[np.ndarray, np.ndarray]:
    """Return (center, half_extents) for an STL mesh with slight inset."""
    mesh = trimesh.load(stl_path, force="mesh")
    bmin, bmax = mesh.bounds
    center = 0.5 * (bmin + bmax)
    half = np.maximum(0.5 * (bmax - bmin) - shrink, 0.004)
    return center, half


def _build_scene_xml(
    robot_xml_name: str,
    init_pos: tuple[float, float, float],
    init_quat: tuple[float, float, float, float],
    home_qpos: list[float],
) -> str:
    qpos_str = " ".join(f"{v:.5f}" for v in [*init_pos, *init_quat, *home_qpos])
    ctrl_str = " ".join(f"{v:.5f}" for v in home_qpos)
    return f"""<mujoco model="thingdroid_scene">
  <include file="{robot_xml_name}"/>

  <statistic center="0 0 0.08" extent="0.35"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="135" elevation="-20"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>

  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane" condim="3" friction="1.0 0.005 0.0001"/>
  </worldbody>

  <keyframe>
    <key name="HOME" qpos="{qpos_str}" ctrl="{ctrl_str}"/>
  </keyframe>
</mujoco>
"""


def _patch_urdf_with_floating_root(urdf_path: Path, assets_dir: Path, mesh_src_dir: Path) -> str:
    """Wrap URDF with `root_body` aligned to the real BNO055 IMU frame (+X=pinky, +Y=middle/forward, +Z=back-of-hand/up).

    Keeps the original URDF `base_link` name untouched and attaches it to `root_body` via a fixed
    joint rotated by `rpy=(+pi/2, 0, pi)`. MuJoCo's `fusestatic="true"` fuses `base_link` and
    `palm_s1..s3` into `root_body` with exact rotated inertia, CoM, and child transforms.
    """
    raw_xml = _patch_urdf_for_mujoco(urdf_path, assets_dir, mesh_src_dir)
    root = ET.fromstring(raw_xml)

    world_link = ET.Element("link", {"name": "world_root"})
    root_body = ET.Element("link", {"name": "root_body"})

    root_joint = ET.Element("joint", {"name": "root_freejoint", "type": "floating"})
    ET.SubElement(root_joint, "parent", {"link": "world_root"})
    ET.SubElement(root_joint, "child", {"link": "root_body"})
    ET.SubElement(root_joint, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})

    align_joint = ET.Element("joint", {"name": "root_to_base_link_fixed", "type": "fixed"})
    ET.SubElement(align_joint, "parent", {"link": "root_body"})
    ET.SubElement(align_joint, "child", {"link": "base_link"})
    ET.SubElement(align_joint, "origin", {"xyz": "0 0 0", "rpy": f"{math.pi / 2.0} 0 {math.pi}"})

    # Insert after <mujoco>
    root.insert(1, world_link)
    root.insert(2, root_body)
    root.insert(3, root_joint)
    root.insert(4, align_joint)
    return ET.tostring(root, encoding="unicode")


def convert_urdf_to_mjcf(
    urdf_path: Path = DEFAULT_URDF,
    mesh_dir: Path = DEFAULT_MESH_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    robot_xml_name: str = "thingdroid_right.xml",
) -> Path:
    """Run full URDF -> MJCF conversion and validate compilation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = out_dir / "assets"
    link_stl, tip_meta, parent_child_pairs = _extract_urdf_metadata(urdf_path)
    patched_urdf = _patch_urdf_with_floating_root(urdf_path, assets_dir, mesh_dir)

    mesh_stems = {p.stem for p in assets_dir.glob("*.STL") if "__" not in p.stem}
    dae_materials, mesh_subparts = _extract_dae_materials_and_submeshes(
        mesh_dir=mesh_dir,
        assets_dir=assets_dir,
        mesh_stems=mesh_stems,
    )

    mesh_assets = {p.name: p.read_bytes() for p in assets_dir.glob("*.STL")}
    spec = mujoco.MjSpec.from_string(patched_urdf, assets=mesh_assets)
    spec.modelname = "thingdroid_right"
    spec.compiler.meshdir = "assets"
    spec.compiler.autolimits = True

    # Register COLLADA materials on the MjSpec
    for mat in dae_materials.values():
        mj_mat = spec.add_material()
        mj_mat.name = mat.name
        mj_mat.rgba = list(mat.rgba)
        mj_mat.specular = mat.specular
        mj_mat.shininess = mat.shininess

    # Register split sub-meshes for multi-material links
    registered_meshes = {m.name for m in spec.meshes}
    for subparts in mesh_subparts.values():
        for sub_name, _ in subparts:
            if sub_name not in registered_meshes:
                mj_mesh = spec.add_mesh()
                mj_mesh.name = sub_name
                mj_mesh.file = f"{sub_name}.STL"
                registered_meshes.add(sub_name)

    # Mark all imported STL geoms as visual-only and apply per-material sub-meshes
    unused_orig_meshes: set[str] = set()
    for geom in list(spec.geoms):
        geom.contype = 0
        geom.conaffinity = 0
        geom.group = 2
        geom.density = 0.0
        orig_mesh = geom.meshname
        subparts = mesh_subparts.get(orig_mesh)
        if not subparts:
            geom.rgba = [0.85, 0.85, 0.88, 1.0]
            continue

        first_sub, first_mat = subparts[0]
        geom.meshname = first_sub
        geom.material = first_mat
        if len(subparts) > 1:
            unused_orig_meshes.add(orig_mesh)
            parent_body = geom.parent
            geom_frame = geom.frame
            for sub_name, mat_name in subparts[1:]:
                sub_geom = parent_body.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_MESH,
                    meshname=sub_name,
                    material=mat_name,
                    pos=list(geom.pos),
                    quat=list(geom.quat),
                    contype=0,
                    conaffinity=0,
                    group=2,
                    density=0.0,
                )
                if geom_frame is not None:
                    sub_geom.set_frame(geom_frame)

    # Drop unreferenced combined mesh assets after multi-material splitting
    for mj_mesh in list(spec.meshes):
        if mj_mesh.name in unused_orig_meshes:
            spec.delete(mj_mesh)
    for stem in unused_orig_meshes:
        stale = assets_dir / f"{stem}.STL"
        if stale.exists():
            stale.unlink()

    # Verify root_body exists
    root_body = spec.body("root_body")
    assert root_body is not None, "Expected root_body in MjSpec"

    # Configure joint defaults and add position actuators for standalone viewing/stance testing
    hinge_joints = []
    for joint in spec.joints:
        if joint.type == mujoco.mjtJoint.mjJNT_HINGE:
            joint.armature = 0.0018
            joint.damping = [0.05, 0.0, 0.0]
            joint.frictionloss = 0.01
            hinge_joints.append(joint)
            act = spec.add_actuator()
            act.name = f"{joint.name}_act"
            act.target = joint.name
            act.trntype = mujoco.mjtTrn.mjTRN_JOINT
            act.dyntype = mujoco.mjtDyn.mjDYN_NONE
            act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            kp = 12.0
            kv = 0.3
            act.gainprm[0] = kp
            act.biasprm[1] = -kp
            act.biasprm[2] = -kv
            act.forcelimited = True
            act.forcerange = [-0.92, 0.92]
            act.ctrllimited = True
            act.ctrlrange = list(joint.range)

    assert len(hinge_joints) == 20, f"Expected 20 hinge joints, got {len(hinge_joints)}"

    # Add primitive collision geoms per active body (skip fixed tactile pads *_s1/s2/s3
    # and `root_body` since `base_link` holds the palm STL and fuses into `root_body`)
    for body in spec.bodies:
        bname = body.name
        if bname in ("world", "root_body") or bname.endswith(("_s1", "_s2", "_s3")):
            continue
        if bname in link_stl:
            stl_path = mesh_dir / link_stl[bname]
            shrink = 0.003 if bname == "base_link" else 0.0015
            center, half = _compute_mesh_box(stl_path, shrink=shrink)
            # For distal links (*_3), trim the -X fingertip end so the named fingertip
            # sphere (*_tip_collision) cleanly owns ground contact without box-corner overlap.
            if bname.endswith("_3"):
                trim = 0.008
                center[0] += trim
                half[0] = max(half[0] - trim, 0.005)
            g = body.add_geom()
            g.name = "palm_collision" if bname == "base_link" else f"{bname}_collision"
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.pos = center.tolist()
            g.size = half.tolist()
            g.group = 3
            g.contype = 1
            g.conaffinity = 1
            g.condim = 1
            g.rgba = [0.2, 0.6, 0.9, 0.35]

    # Add named fingertip collision spheres + tip sites on the 5 distal links (*_3)
    for finger in FINGERS:
        distal_body = spec.body(f"{finger}_3")
        assert distal_body is not None, f"Missing distal body {finger}_3"
        xyz, rot, pad_stl = tip_meta[finger]
        pad_center_local, _ = _compute_mesh_box(mesh_dir / pad_stl, shrink=0.0)
        tip_pos = xyz + rot @ pad_center_local

        tip_geom = distal_body.add_geom()
        tip_geom.name = f"{finger}_tip_collision"
        tip_geom.type = mujoco.mjtGeom.mjGEOM_SPHERE
        tip_geom.pos = tip_pos.tolist()
        tip_geom.size = [TIP_SPHERE_RADIUS, 0.0, 0.0]
        tip_geom.group = 3
        tip_geom.contype = 1
        tip_geom.conaffinity = 1
        tip_geom.condim = 3
        tip_geom.priority = 1
        tip_geom.friction = [1.0, 0.005, 0.0001]
        tip_geom.rgba = [0.95, 0.35, 0.2, 0.6]

        tip_site = distal_body.add_site()
        tip_site.name = f"{finger}_tip"
        tip_site.pos = tip_pos.tolist()
        tip_site.size = [0.005, 0.005, 0.005]
        tip_site.group = 3

    # Add IMU site on root_body (aligned with real BNO055: +X=pinky, +Y=middle/forward, +Z=up)
    urdf_base = spec.body("base_link")
    imu_pos_raw = np.array(urdf_base.ipos if urdf_base is not None else [0.0, 0.0, 0.05])
    # Rotate URDF base_link CoM into root_body frame: [-x, z, y]
    imu_site = root_body.add_site()
    imu_site.name = "imu"
    imu_site.pos = [float(-imu_pos_raw[0]), float(imu_pos_raw[2]), float(imu_pos_raw[1])]
    imu_site.quat = [1.0, 0.0, 0.0, 0.0]
    imu_site.size = [0.008, 0.008, 0.008]
    imu_site.group = 3

    # Add IMU & root sensors (matching microduck_rl / mjlab velocity env contract)
    s_quat = spec.add_sensor()
    s_quat.name = "orientation"
    s_quat.type = mujoco.mjtSensor.mjSENS_FRAMEQUAT
    s_quat.objtype = mujoco.mjtObj.mjOBJ_SITE
    s_quat.objname = "imu"

    s_gyro = spec.add_sensor()
    s_gyro.name = "imu_ang_vel"
    s_gyro.type = mujoco.mjtSensor.mjSENS_GYRO
    s_gyro.objtype = mujoco.mjtObj.mjOBJ_SITE
    s_gyro.objname = "imu"

    s_vel = spec.add_sensor()
    s_vel.name = "imu_lin_vel"
    s_vel.type = mujoco.mjtSensor.mjSENS_VELOCIMETER
    s_vel.objtype = mujoco.mjtObj.mjOBJ_SITE
    s_vel.objname = "imu"

    s_acc = spec.add_sensor()
    s_acc.name = "imu_accel"
    s_acc.type = mujoco.mjtSensor.mjSENS_ACCELEROMETER
    s_acc.objtype = mujoco.mjtObj.mjOBJ_SITE
    s_acc.objname = "imu"

    s_angmom = spec.add_sensor()
    s_angmom.name = "root_angmom"
    s_angmom.type = mujoco.mjtSensor.mjSENS_SUBTREEANGMOM
    s_angmom.objtype = mujoco.mjtObj.mjOBJ_BODY
    s_angmom.objname = "root_body"

    # Exclude parent-child and base-adjacent contact pairs to prevent spurious self-collisions
    excluded: set[tuple[str, str]] = set()
    for p, c in parent_child_pairs:
        p_name = "root_body" if p == "base_link" else p
        pair = tuple(sorted((p_name, c)))
        if pair not in excluded:
            ex = spec.add_exclude()
            ex.bodyname1, ex.bodyname2 = p_name, c
            excluded.add(pair)
    # Also exclude *_0 <-> *_2 and root_body <-> *_1 (proximal knuckles near palm)
    for finger in FINGERS:
        for b1, b2 in [("root_body", f"{finger}_1"), (f"{finger}_0", f"{finger}_2"), (f"{finger}_1", f"{finger}_3")]:
            pair = tuple(sorted((b1, b2)))
            if pair not in excluded:
                ex = spec.add_exclude()
                ex.bodyname1, ex.bodyname2 = b1, b2
                excluded.add(pair)

    # Compile to validate before writing
    model = spec.compile()
    total_mass = float(np.sum(model.body_mass))
    n_robot_bodies = model.nbody - 1
    print(
        f"[convert_urdf_to_mjcf] Compiled OK: bodies={n_robot_bodies} (excl. world), "
        f"joints={model.njnt} (1 free + 20 hinge), total_mass={total_mass:.4f} kg"
    )

    robot_xml_path = out_dir / robot_xml_name
    xml_text = spec.to_xml()
    robot_xml_path.write_text(xml_text, encoding="utf-8")

    # Emit scene.xml synchronized with HOME_FRAME SSOT in thingdroid_constants.py
    from thingdroid_rl.robot import HOME_FRAME

    joint_names = [f"joint{f}{j}" for f in range(5) for j in range(4)]
    scene_xml_path = out_dir / "scene.xml"
    scene_xml_path.write_text(
        _build_scene_xml(
            robot_xml_name=robot_xml_name,
            init_pos=tuple(float(v) for v in HOME_FRAME.pos),
            init_quat=tuple(float(v) for v in HOME_FRAME.rot),
            home_qpos=[float(HOME_FRAME.joint_pos[n]) for n in joint_names],
        ),
        encoding="utf-8",
    )
    print(f"[convert_urdf_to_mjcf] Wrote {robot_xml_path} and {scene_xml_path}")
    return robot_xml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Allegro Hand V6 URDF to MuJoCo MJCF.")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--mesh-dir", type=Path, default=DEFAULT_MESH_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    convert_urdf_to_mjcf(args.urdf, args.mesh_dir, args.out_dir)


if __name__ == "__main__":
    main()
