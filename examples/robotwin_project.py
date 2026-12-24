"""CPU projection for RoboTwin ALOHA-AgileX clean50. No renderer or policy required.

The HDF5 files provide link6 poses, target openings and calibration but no depth/IDs.
'projected' uses nominal joint travel. 'envelope' covers the possible finger sweep.
Both are geometric estimates and can include occluded pixels.
"""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import h5py
import numpy as np
import yaml
from numba import njit
from scipy.spatial.transform import Rotation

from .robotwin import DATA, decode_rgb
from .robotwin_end_effector import MASKS

SIDES = ("left", "right")
HW = (240, 320)


def vector(text):
    return np.fromstring(text, sep=" ")


def mesh(path):
    """Read the single, unscaled and untransformed triangle mesh in each ALOHA .dae."""
    doc = ET.parse(path)
    (geom,) = doc.findall(".//{*}geometry")
    (tri,) = geom.findall(".//{*}triangles")
    (transform,) = doc.findall(".//{*}matrix")
    np.testing.assert_allclose(vector(transform.text).reshape(4, 4), np.eye(4))
    source = geom.find(".//{*}vertices/{*}input[@semantic='POSITION']").get("source")[1:]
    vertices = vector(geom.find(f".//{{*}}source[@id='{source}']/{{*}}float_array").text)
    stride = max(int(i.get("offset")) for i in tri.findall("{*}input")) + 1
    pos = int(tri.find("{*}input[@semantic='VERTEX']").get("offset"))
    faces = np.fromstring(tri.find("{*}p").text, sep=" ", dtype=np.int32)
    return vertices.reshape(-1, 3), faces.reshape(-1, stride)[:, pos].copy().reshape(-1, 3)


def geometry(assets):
    config = yaml.safe_load((assets / "config.yml").read_text())
    urdf = assets / config["urdf_path"]
    xml = ET.parse(urdf)
    parts = []
    for i in (6, 7, 8):
        spec = xml.find(f"link[@name='fl_link{i}']/visual")
        path = spec.find("geometry/mesh").get("filename")
        vertices, faces = mesh(urdf.parent / path)
        for side in ("fl", "fr"):
            visual = xml.find(f"link[@name='{side}_link{i}']/visual")
            if visual.find("geometry/mesh").get("filename") != path:
                raise ValueError("Expected matching left and right gripper meshes")
            for field in ("xyz", "rpy"):
                if vector(visual.find("origin").get(field)).any():
                    raise ValueError("Expected identity link-to-visual transforms")
        if i == 6:
            parts.append((vertices, faces, None, None))
            continue
        joint = xml.find(f"joint[@name='fl_joint{i}']")
        origin = vector(joint.find("origin").get("xyz"))
        axis = vector(joint.find("axis").get("xyz"))
        limits = [float(joint.find("limit").get(k)) for k in ("lower", "upper")]
        for side in ("fl", "fr"):
            j = xml.find(f"joint[@name='{side}_joint{i}']")
            if j.get("type") != "prismatic" or vector(j.find("origin").get("rpy")).any():
                raise ValueError("Expected parallel sliding fingers")
            np.testing.assert_allclose(
                [float(j.find("limit").get(k)) for k in ("lower", "upper")], limits
            )
            np.testing.assert_allclose(vector(j.find("axis").get("xyz")), axis)
            np.testing.assert_allclose(vector(j.find("origin").get("xyz")), origin)
        parts.append((vertices + origin, faces, axis, limits))
    if config["gripper_bias"] != 0.12 or config["ee_joints"] != ["fl_joint6", "fr_joint6"]:
        raise ValueError("This example supports the clean50 ALOHA-AgileX geometry")
    return config, parts


@njit
def raster(uv, faces, image):
    """Union of projected triangles, sampled at pixel centers and clipped to the frame."""
    h, w = image.shape
    for a, b, c in faces:
        ax, ay = uv[a, 0], uv[a, 1]
        bx, by = uv[b, 0], uv[b, 1]
        cx, cy = uv[c, 0], uv[c, 1]
        x0 = max(0, int(np.ceil(min(ax, bx, cx) - 0.5)))
        x1 = min(w - 1, int(np.floor(max(ax, bx, cx) - 0.5)))
        y0 = max(0, int(np.ceil(min(ay, by, cy) - 0.5)))
        y1 = min(h - 1, int(np.floor(max(ay, by, cy) - 0.5)))
        if x1 < x0 or y1 < y0:
            continue
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(area) < 1e-12:
            continue
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                if image[y, x]:
                    continue
                dx, dy = x + 0.5 - ax, y + 0.5 - ay
                u = (dx * (cy - ay) - dy * (cx - ax)) / area
                v = ((bx - ax) * dy - (by - ay) * dx) / area
                if u >= 0 and v >= 0 and u + v <= 1:
                    image[y, x] = True


def project_points(xyz, projection):
    points = xyz @ projection[:, :3].T + projection[:, 3]
    if not np.isfinite(points).all() or (points[:, 2] <= 0).any():
        raise ValueError("Check head calibration. Mesh crosses or lies behind the camera plane.")
    return np.ascontiguousarray(points[:, :2] / points[:, 2:])


def render(model, link_to_camera, k, opening, hw=HW):
    config, parts = model
    p = k @ link_to_camera
    lower, upper = config["gripper_scale"]
    travel = lower + opening * (upper - lower)
    projected = np.zeros(hw, dtype=bool)
    sweep = np.zeros(hw, dtype=np.uint8)
    for vertices, faces, axis, limits in parts:
        if axis is None:
            uv = project_points(vertices, p)
        else:
            uv = project_points(vertices + axis * np.clip(travel, *limits), p)
            # A prismatic joint translates all points along one axis. The projected
            # hull at both limits contains every intermediate position in front of K.
            ends = np.vstack([vertices + axis * limit for limit in limits])
            bounds = project_points(ends, p)
            hull = cv2.convexHull(np.rint((bounds - 0.5) * 16).astype(np.int32))
            cv2.fillConvexPoly(sweep, hull, 1, shift=4)
        raster(uv, faces, projected)
    return projected, projected | (sweep != 0)


def read_transforms(file, model):
    """Camera coordinates use OpenCV x right, y down, z forward. Poses are in meters."""
    head = file["observation/head_camera"]
    k = head["intrinsic_cv"][:].astype(float)
    e = head["extrinsic_cv"][:].astype(float)
    poses = np.stack([file[f"endpose/{s}_endpose"][:] for s in SIDES], axis=1)
    opening = np.stack([file[f"endpose/{s}_gripper"][:] for s in SIDES], axis=1)
    # RoboTwin get_arm_pose() calls get_*_ee_pose(), which for this embodiment
    # reconstructs link6. The stored quaternion order is wxyz. Check against both
    # calibrated wrist poses, independently of observations of the gripper in RGB.
    r = Rotation.from_quat(poses[:, :, [4, 5, 6, 3]].reshape(-1, 4)).as_matrix()
    r = r.reshape(len(e), 2, 3, 3)
    wr = np.stack([file[f"observation/{s}_camera/cam2world_gl"][:] for s in SIDES], axis=1)
    gl_to_link = (
        np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]]) @ Rotation.from_euler("y", -0.4).as_matrix()
    )
    actual = wr[:, :, :3, :3] @ gl_to_link
    pos = wr[:, :, :3, 3] - actual @ np.array([0.07, 0.032, 0.065])
    np.testing.assert_allclose(poses[:, :, :3], pos, atol=2e-6, rtol=0)
    np.testing.assert_allclose(r, actual, atol=2e-6, rtol=0)
    e_r = e[:, None, :, :3]
    link_r = e_r @ r
    link_t = e_r @ poses[:, :, :3, None] + e[:, None, :, 3:]
    link_to_camera = np.concatenate([link_r, link_t], axis=-1)
    tcp = link_t[..., 0] + model[0]["gripper_bias"] * link_r[..., 0]
    uvz = (k[:, None] @ tcp[..., None])[..., 0]
    valid = uvz[..., 2] > 0
    uv = np.full_like(uvz[..., :2], np.nan)
    np.divide(uvz[..., :2], uvz[..., 2:], out=uv, where=valid[..., None])
    inside = valid & ((uv >= 0) & (uv < HW[::-1])).all(axis=-1)
    return k, link_to_camera, opening, tcp, uv, inside


def project_episode(source, model):
    with h5py.File(source) as file:
        k, link, g, tcp, uv, inside = read_transforms(file, model)
        rgb = file["observation/head_camera/rgb"]
        if len(rgb) != len(g) or decode_rgb(rgb[0]).shape[:2] != HW:
            raise ValueError("Expected one 320x240 head-camera image per gripper state")
    projected = np.empty((*g.shape, *HW), dtype=bool)
    envelope = np.empty_like(projected)
    for i, arm in np.ndindex(g.shape):
        projected[i, arm], envelope[i, arm] = render(model, link[i, arm], k[i], g[i, arm])
    return {
        "t": np.arange(len(g)),
        "sides": SIDES,
        "link6_to_camera": link,
        "tcp_camera": tcp,
        "tcp_uv": uv,
        "tcp_in_frame": inside,
        "projected": projected,
        "envelope": envelope,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path, help="aloha-agilex asset directory")
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=MASKS)
    parser.add_argument("--episodes", type=int, nargs="+", default=range(50))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = geometry(args.assets)
    for episode in args.episodes:
        result = project_episode(args.root / f"data/episode{episode}.hdf5", model)
        target = args.output / f"episode{episode}.npz"
        with target.open("xb") as out:
            np.savez_compressed(out, **result)
        print(target, len(result["t"]), flush=True)
