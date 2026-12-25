"""Recent keyframe 3D points for local-map tracking."""
import numpy as np
import torch
from .local_ba import bundle_adjust

MAX_BA_ERR_PX = 5.0     # after bundle adjustment, a sighting further than this from its point is a wrong match


# 3D points in the odom frame, shared by the keyframes that see them. Each new sighting is averaged in, so one noisy
# depth reading matters less. Depth noise grows with z^2, so a sighting weighs 1 / z^4
class LocalMap:
    def __init__(self, window=10, radius_px=8.0, min_cos=0.8, ba_window=8):
        self.window = window        # keyframes a point stays searchable after it was last seen
        self.radius_px = radius_px  # how far from its projection a point's match may be
        self.min_cos = min_cos      # least descriptor similarity of such a match
        self.ba_window = ba_window  # keyframes adjusted together
        self.clear()

    def clear(self):
        self.X = np.empty((0, 3))
        self.weight = np.empty(0)
        self.desc = np.empty((0, 64), np.float32)
        self.seen = np.empty(0, int)    # last keyframe that saw the point
        self.kfs = []                   # last keyframes: pose T in odom, and what they saw (ids, px, z)

    def __len__(self):
        return len(self.X)

    def add(self, X, z, desc, kf_id):
        n = len(self.X)
        self.X = np.vstack([self.X, X])
        self.weight = np.r_[self.weight, z ** -4.0]
        self.desc = np.vstack([self.desc, desc])
        self.seen = np.r_[self.seen, np.full(len(X), kf_id)]
        return np.arange(n, len(self.X))

    def observe(self, ids, X, z, desc, kf_id):
        w = z ** -4.0
        total = self.weight[ids] + w
        self.X[ids] += (X - self.X[ids]) * (w / total)[:, None]
        self.weight[ids] = total
        self.desc[ids] = desc
        self.seen[ids] = kf_id

    # Forgets points not seen for `window` keyframes, so long runs don't grow. Returns `ids` renumbered
    def drop_old(self, ids, kf_id):
        keep = self.seen > kf_id - self.window
        new = np.append(np.where(keep, np.cumsum(keep) - 1, -1), -1)    # the last entry keeps -1 at -1
        self.X, self.weight, self.desc, self.seen = self.X[keep], self.weight[keep], self.desc[keep], self.seen[keep]
        for k in self.kfs:
            k["ids"] = new[k["ids"]]
        return new[ids]

    # Remembers what a keyframe saw. T: camera pose in odom, ids: map point of each feature (-1 = none)
    def add_keyframe(self, T, ids, px, z):
        self.kfs = self.kfs[-(self.ba_window - 1):] + [dict(T=T.copy(), ids=ids, px=px, z=z)]

    # Local bundle adjustment: refines the last keyframes' poses together with the points that at least two of them see.
    # The two oldest stay put, so the map can't drift away from the poses already published
    def adjust(self, K):
        kfs = self.kfs
        if len(kfs) < 3:
            return
        cam = np.concatenate([np.full(len(k["ids"]), i) for i, k in enumerate(kfs)])
        ids, px, z = (np.concatenate([k[n] for k in kfs]) for n in ("ids", "px", "z"))
        on = ids >= 0
        cam, px, z = cam[on], px[on], z[on]
        pts, pt, count = np.unique(ids[on], return_inverse=True, return_counts=True)
        shared = count >= 2
        if shared.sum() < 20:
            return
        m, new = shared[pt], np.cumsum(shared) - 1
        old = [k["T"].copy() for k in kfs]
        T, X, err = bundle_adjust(np.linalg.inv(np.stack(old)), self.X[pts[shared]], cam[m], new[pt[m]], px[m], z[m], K)
        T = np.linalg.inv(T)
        for i, k in enumerate(kfs):     # points that only one keyframe saw move along with it
            mine = pts[pt[~m & (cam == i)]]
            D = T[i] @ np.linalg.inv(old[i])
            self.X[mine] = self.X[mine] @ D[:3, :3].T + D[:3, 3]
            k["T"] = T[i]
        self.X[pts[shared]] = X
        # forget the sightings that still disagree
        flat = np.concatenate([k["ids"] for k in kfs])
        flat[np.flatnonzero(on)[np.flatnonzero(m)[err > MAX_BA_ERR_PX]]] = -1
        for k, part in zip(kfs, np.split(flat, np.cumsum([len(k["ids"]) for k in kfs])[:-1])):
            k["ids"] = part

    # Matches the points to features by projecting them with the pose T_cur_odom. free: features that may be used,
    # skip: points already matched. Returns (point ids, feature indices), each point and each feature at most once
    def match(self, T_cur_odom, K, size, px, desc, free, skip, device="cpu"):
        none = np.empty(0, int), np.empty(0, int)
        ok = np.ones(len(self), bool)
        ok[skip] = False
        ids, feats = np.flatnonzero(ok), np.flatnonzero(free)
        if len(ids) == 0 or len(feats) == 0:
            return none
        Xc = self.X[ids] @ T_cur_odom[:3, :3].T + T_cur_odom[:3, 3]
        front = Xc[:, 2] > 0.1
        ids, Xc = ids[front], Xc[front]
        uv = Xc[:, :2] / Xc[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
        inside = np.all((uv >= 0) & (uv < size), axis=1)
        ids, uv = ids[inside], uv[inside]
        if len(ids) == 0:
            return none

        def dev(a):
            return torch.from_numpy(np.asarray(a, np.float32)).to(device)
        with torch.inference_mode():
            cos = dev(self.desc[ids]) @ dev(desc[feats]).T
            cos[torch.cdist(dev(uv), dev(px[feats])) > self.radius_px] = -1
            best, j = cos.max(1)
            mutual = cos.max(0).indices[j] == torch.arange(len(ids), device=cos.device)
            good = (mutual & (best > self.min_cos)).cpu().numpy()
            j = j.cpu().numpy()
        return ids[good], feats[j[good]]
