# Online loop closure for run_offline.py: every tracker keyframe goes through slam_core.loop_closure
# (place recognition -> PnP verification -> odometry gate -> confirmation -> consistency).
# Keyframe ids are the tracker's, which match the ids run_offline writes to keyframes.txt, so the loops can go
# straight into slam_tools/backend/replay_vo_keyframes.py --loops.
import numpy as np

from slam_core.frontend.features import Features
from slam_core.frontend.tracker import undistort
from slam_core.loop_closure import BagOfWords, LoopClosureDetector, LoopParams, PnPVerifier


class OnlineLoops:
    # matcher: the tracker's (reuses its XFeat model). image_size: (width, height)
    def __init__(self, matcher, K, dist, image_size, vocab_kfs=40, words=500, params=None):
        self.matcher, self.K, self.dist, self.size = matcher, K, dist, image_size
        self.vocab_kfs = vocab_kfs
        self.encoder = BagOfWords(words)
        self.detector = LoopClosureDetector(PnPVerifier(self._match, K, image_size), params or LoopParams())
        self.kfs, self.backlog, self.active = {}, [], {}
        self.n_verified = 0

    @staticmethod
    def _feats(kf):
        return Features(keypoints=kf.keypoints, scores=np.ones(len(kf.keypoints), np.float32),
                        descriptors=kf.descriptors)

    # For PnPVerifier: 3D points in the old keyframe, matched to pixels in the new one
    def _match(self, old_id, new_id):
        old, new = self.kfs[old_id], self.kfs[new_id]
        if len(old.keypoints) < 10 or len(new.keypoints) < 10:
            return np.zeros((0, 3)), np.zeros((0, 2))
        self.n_verified += 1
        m = self.matcher.match(self._feats(old), self._feats(new), self.size)
        X = old.points_3d[m.idx_a].astype(np.float64)
        px = undistort(new.keypoints[m.idx_b], self.K, self.dist)
        return X, px

    # Feed one keyframe. Returns the loops accepted because of it (usually none)
    def add(self, kf):
        if kf.keypoints is None or kf.descriptors is None or kf.points_3d is None:
            raise ValueError("keyframe has no features for loop closure")
        self.kfs[kf.id] = kf
        if self.encoder.centers is None:                 # train the vocabulary on the first keyframes, then catch up
            self.backlog.append(kf)
            if len(self.backlog) < self.vocab_kfs:
                return []
            self.encoder.fit([k.descriptors for k in self.backlog])
            todo, self.backlog = self.backlog, []
        else:
            todo = [kf]
        added = []
        for k in todo:
            up = self.detector.process(k, self.encoder.encode(k.descriptors))
            for L in up.added:
                self.active[L.id] = L
                added.append(L)
            for lid in up.retracted:
                self.active.pop(lid, None)
        return added

    # Loops currently believed, in keyframe order
    def loops(self):
        return sorted(self.active.values(), key=lambda L: L.new_id)
