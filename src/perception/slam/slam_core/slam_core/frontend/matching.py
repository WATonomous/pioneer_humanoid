"""Descriptor matching."""
from dataclasses import dataclass
import numpy as np
import torch
from kornia.feature.lightglue import filter_matches, normalize_keypoints

MIN_CONF = 0.1  # LighterGlue match threshold (XFeat's default)


@dataclass
# holds the two index arrays so the beypoints line up row by row
class Matches:
    """ Index pairs: features_a[idx_a[k]] matches_b[idx_b[k]] """

    idx_a: np.ndarray  # (M,) int
    idx_b: np.ndarray  # (M,) int

    def __len__(self):
        return len(self.idx_a)

# LighterGlue from normalized keypoints + descriptors to (M, 2) index pairs. What kornia's LightGlue.forward does when it
# has nothing to prune, without its input checks, so that it can be traced


class LighterGlueCore(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, kps_a, kps_b, desc_a, desc_b):
        net = self.net
        a, b = net.input_proj(desc_a), net.input_proj(desc_b)
        enc_a, enc_b = net.posenc(kps_a), net.posenc(kps_b)
        for layer in net.transformers:
            a, b = layer(a, b, enc_a, enc_b)
        scores, _ = net.log_assignment[net.conf.n_layers - 1](a, b)
        m = filter_matches(scores, MIN_CONF)[0][0]
        idx = torch.nonzero(m > -1).squeeze(-1)
        return torch.stack([idx, m[idx]], -1)


# reuses the extractors model instead of loading xfeat again


class Matcher:
    """LighterGlue on XFeat features. Reuses the extractor's model so XFeat loads once."""

    def __init__(self, extractor):
        self.model = extractor.model
        self.device = extractor.device
        self.traced = None  # LighterGlue without the Python overhead between its ~1700 GPU calls, made on first use

    def _pack(self, f, image_size):
        return {"keypoints": torch.from_numpy(f.keypoints).to(self.device),
                "descriptors": torch.from_numpy(f.descriptors).to(self.device),
                "image_size": image_size}

    def match(self, a, b, image_size):
        """a, b: Features. image_size: (width, height). Returns Matches."""
        if len(a.keypoints) == 0 or len(b.keypoints) == 0:
            return Matches(np.empty(0, np.int64), np.empty(0, np.int64))
        if self._can_trace(a, b):
            idx = self._match_traced(a, b, image_size)
        else:
            res = self.model.match_lighterglue(self._pack(a, image_size), self._pack(b, image_size), min_conf=MIN_CONF)
            idx = np.asarray(res[2], dtype=np.int64).reshape(-1, 2)
        return Matches(idx[:, 0], idx[:, 1])

    # Only on the GPU, and only when LightGlue would not prune: it drops points when an image has more than ~1500
    def _can_trace(self, a, b):
        if self.device != "cuda":
            return False
        if self.model.lighterglue is None:
            return False    # the first match goes through XFeat, which loads the weights
        limit = self.model.lighterglue.net.pruning_min_kpts(torch.device("cuda"))
        return max(len(a.keypoints), len(b.keypoints)) <= limit

    @torch.inference_mode()
    def _match_traced(self, a, b, image_size):
        size = torch.tensor([image_size], device=self.device)
        kps = [normalize_keypoints(torch.from_numpy(f.keypoints).to(self.device)[None], size) for f in (a, b)]
        desc = [torch.from_numpy(f.descriptors).to(self.device)[None] for f in (a, b)]
        if self.traced is None:
            self.traced = torch.jit.trace(LighterGlueCore(self.model.lighterglue.net), (*kps, *desc), check_trace=False)
        return self.traced(*kps, *desc).cpu().numpy()
