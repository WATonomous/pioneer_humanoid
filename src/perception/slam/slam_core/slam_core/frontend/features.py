"""Feature detection and description."""
from dataclasses import dataclass

import numpy as np
import time
import torch

from slam_core.threads import limit_cpu_threads


@dataclass
class Features:
    """Keypoints for one image. All arrays share the same row order."""

    keypoints: np.ndarray    # (N, 2) float32, pixel (x, y)
    scores: np.ndarray       # (N,)
    descriptors: np.ndarray  # (N, 64) float32


def grid_select(kps, scores, h, w, cell=40, per_cell=6):
    """Indices of the top `per_cell` keypoints (by score) in each cell x cell block."""
    cell_id = (kps[:, 1] // cell).astype(int) * (w // cell + 1) + (kps[:, 0] // cell).astype(int)
    order = np.argsort(-scores)                         # best first
    by_cell = np.argsort(cell_id[order], kind="stable")  # grouped by cell, still best first inside each one
    cells = cell_id[order][by_cell]
    rank = np.arange(len(cells)) - np.searchsorted(cells, cells)    # 0 = best of its cell
    return order[np.sort(by_cell[rank < per_cell])]


class TracedNet(torch.nn.Module):
    """XFeat's network, traced once per input shape: the same GPU kernels without the Python overhead between them.
        Not frozen on purpose: freezing merges layers, which changes the output slightly
    """

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.traced = {}

    def forward(self, x):
        if x.shape not in self.traced:
            self.traced[x.shape] = torch.jit.trace(self.net, x, check_trace=False)
        return self.traced[x.shape](x)


class FeatureExtractor:
    """ XFeat, then a score filter and grid selection. 
        extract() takes a uint8 image and returns the features
        last_ms is the netowrk time of the last call
        last_post_ms is filter + grid
    """

    def __init__(self, top_k=4000, min_score=0.01, cell=40, per_cell=6, device=None):
        limit_cpu_threads()
        self.top_k = top_k
        self.min_score = min_score
        self.cell = cell
        self.per_cell = per_cell
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torch.hub.load(
            "verlab/accelerated_features", "XFeat", pretrained=True, top_k=top_k
        ).to(self.device)
        if self.device == "cuda":
            torch.jit.set_fusion_strategy([])   # fused kernels round differently
            self.model.net = TracedNet(self.model.net)
        self.last_ms = 0.0
        self.last_post_ms = 0.0

    def extract(self, image):
        h, w = image.shape[:2]

        self._sync()
        t0 = time.perf_counter()
        out = self.model.detectAndCompute(image, top_k=self.top_k)[0]
        self._sync()
        t1 = time.perf_counter()

        kps = out["keypoints"].cpu().numpy()
        scores = out["scores"].cpu().numpy()
        desc = out["descriptors"].cpu().numpy()

        good = np.where(scores >= self.min_score)[0]
        keep = good[grid_select(kps[good], scores[good], h, w, self.cell, self.per_cell)]
        t2 = time.perf_counter()

        self.last_ms = (t1 - t0) * 1000
        self.last_post_ms = (t2 - t1) * 1000
        return Features(kps[keep], scores[keep], desc[keep])

    def _sync(self):
        if self.device == "cuda":
            torch.cuda.synchronize()
