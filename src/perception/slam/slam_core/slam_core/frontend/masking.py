"""Masks the robot's own arms out of the image, given its joint angles.

The arms move with the robot, not with the room, so a feature on them pulls the camera pose along. We know where they
are: the joint angles and the URDF give each link's pose, and the link's collision box, projected into the image, covers
it. Set Frame.mask to the result and the tracker ignores those pixels.
"""
import xml.etree.ElementTree as ET

import cv2
import numpy as np

EDGES = [(i, i | b) for i in range(8) for b in (1, 2, 4) if not i & b]     # corner pairs of a box


def _rotation(axis, angle):
    return cv2.Rodrigues(np.asarray(axis, float) * angle)[0]


# <origin xyz rpy> -> 4x4
def _origin(node):
    T = np.eye(4)
    o = node.find("origin")
    if o is not None:
        r, p, y = (float(v) for v in o.get("rpy", "0 0 0").split())
        T[:3, :3] = _rotation([0, 0, 1], y) @ _rotation([0, 1, 0], p) @ _rotation([1, 0, 0], r)
        T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
    return T


class RobotMask:
    """T_link_cam: camera pose (x right, y down, z forward) in `camera_link`, from the camera-to-robot calibration.

    skip: links that are never masked. By default only the link the camera sits on.
    margin_px: grows the mask, to cover calibration and timing errors.
    """

    def __init__(self, urdf_path, camera_link, T_link_cam, skip=None, margin_px=12, near=0.02):
        root = ET.parse(urdf_path).getroot()
        self.camera_link, self.T_link_cam = camera_link, np.asarray(T_link_cam, float)
        R = self.T_link_cam[:3, :3]
        if not np.allclose(R @ R.T, np.eye(3), atol=1e-4) or np.linalg.det(R) < 0:
            raise ValueError("T_link_cam is not a valid pose: its rotation part is not a rotation")
        self.margin_px, self.near = margin_px, near
        skip = {camera_link} if skip is None else set(skip)
        self.joints = {}    # child link -> (parent link, joint name, type, origin, axis, mimic)
        for j in root.findall("joint"):
            axis, mimic = j.find("axis"), j.find("mimic")
            axis = np.array([float(v) for v in axis.get("xyz").split()] if axis is not None else [1.0, 0, 0])
            if mimic is not None:
                mimic = mimic.get("joint"), float(mimic.get("multiplier", 1)), float(mimic.get("offset", 0))
            self.joints[j.find("child").get("link")] = (j.find("parent").get("link"), j.get("name"), j.get("type"),
                                                        _origin(j), axis / np.linalg.norm(axis), mimic)
        self.boxes = []     # (link, 8 corners in the link frame)
        unit = np.array([[(i >> k & 1) - 0.5 for k in range(3)] for i in range(8)])
        for link in root.findall("link"):
            for c in link.findall("collision"):
                box = c.find("geometry/box")
                if box is not None and link.get("name") not in skip:
                    T = _origin(c)
                    corners = unit * [float(v) for v in box.get("size").split()]
                    self.boxes.append((link.get("name"), corners @ T[:3, :3].T + T[:3, 3]))
        if not self.boxes:
            raise ValueError(f"{urdf_path}: no collision boxes to mask")

    # 4x4 pose of every needed link in the root link. joints: {name: rad or m}; a missing joint is an error, not 0
    def link_poses(self, joints):
        poses = {}

        def pose(link):
            if link not in poses:
                if link not in self.joints:
                    poses[link] = np.eye(4)
                    return poses[link]
                parent, name, kind, origin, axis, mimic = self.joints[link]
                T = pose(parent) @ origin
                if kind != "fixed":
                    q = joints[name] if mimic is None or name in joints else joints[mimic[0]] * mimic[1] + mimic[2]
                    move = np.eye(4)
                    if kind == "prismatic":
                        move[:3, 3] = axis * q
                    else:
                        move[:3, :3] = _rotation(axis, q)
                    T = T @ move
                poses[link] = T
            return poses[link]
        for link in {b[0] for b in self.boxes} | {self.camera_link}:
            pose(link)
        return poses

    # (H, W) bool for Frame.mask: True = usable pixel, False = robot. size: (width, height)
    def __call__(self, joints, K, size):
        w, h = size
        covered = np.zeros((h, w), np.uint8)
        poses = self.link_poses(joints)
        T_cam_root = np.linalg.inv(poses[self.camera_link] @ self.T_link_cam)
        for link, corners in self.boxes:
            T = T_cam_root @ poses[link]
            P = corners @ T[:3, :3].T + T[:3, 3]
            front = P[:, 2] > self.near
            if not front.any():
                continue
            pts = [P[front]]
            if not front.all():     # partly behind the camera: cut the box at the near plane
                for i, j in EDGES:
                    if front[i] != front[j]:
                        s = (self.near - P[i, 2]) / (P[j, 2] - P[i, 2])
                        pts.append((P[i] + s * (P[j] - P[i]))[None])
            pts = np.vstack(pts)
            uv = pts[:, :2] / pts[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
            hull = cv2.convexHull(np.clip(uv, -1e4, 1e4).astype(np.float32))
            cv2.fillConvexPoly(covered, np.round(hull).astype(np.int32), 1)
        if self.margin_px > 0:
            k = 2 * self.margin_px + 1
            covered = cv2.dilate(covered, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
        return covered == 0
