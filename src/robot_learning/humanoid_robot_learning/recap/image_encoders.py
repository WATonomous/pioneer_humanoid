"""Image value networks for recap/value_image.py: (cameras, arm joints, step instruction) -> logits over return bins.

    encoder  image features                                  reader (trained)                          trained params
    dinov3   frozen DINOv3 ViT-B/16 at 448x592: class +      2-layer transformer, width 256, over the  ~2M
             4 register tokens + patch tokens pooled to a    image tokens + a joints token + a step
             grid x grid layout, per camera                  token, read out by a query token
    gemma3   frozen SigLIP vision tower of Gemma 3 4B at      Gemma 3 270M over [instruction][images]  ~270M
             448x448, Gemma 3-style projector (pool to 256   [joints][query], causal; the query's
             tokens per camera, RMSNorm, linear; trained)    last hidden state gives the logits

gemma3 follows pi*0.6 (arXiv 2511.14759, sec. V-C: "a smaller 670M parameter VLM backbone that is also initialized from
Gemma 3"): 270M text + 400M SigLIP is our reading of that 670M. Both networks take a LeRobotDataset batch (images float
in [0, 1], (B, 3, H, W)) and return (B, bins) logits; the image encoders are frozen in both.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

CAMERAS = ("observation.images.ego", "observation.images.wrist_left")
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
TEXT_TOKENS = 32
GEMMA_TOKENS_PER_IMAGE = 256    # Gemma 3's mm_tokens_per_image


def joints_norm(batch: dict, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (batch["observation.state"].to(mean.device) - mean) / std


class ValueHead(nn.Module):
    """An image value network: forward(batch) gives (B, bins) logits over returns in [-1, 0]."""

    @torch.no_grad()
    def value(self, batch: dict) -> torch.Tensor:
        """Expected normalised return per sample (B,), as recap/value.py's ValueFunction.value."""
        logits = self(batch).float()
        support = torch.linspace(-1.0, 0.0, logits.shape[-1], device=logits.device)
        return torch.softmax(logits, -1) @ support


class DinoValue(ValueHead):
    def __init__(self, args, joint_mean: torch.Tensor, joint_std: torch.Tensor, tasks: int, bins: int):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(args.dinov3_model).eval().requires_grad_(False)
        cfg = self.encoder.config
        self.registers, self.patch, self.grid = getattr(cfg, "num_register_tokens", 0), cfg.patch_size, args.grid
        self.size = (args.dinov3_height, args.dinov3_width)
        tokens, width = len(CAMERAS) * (1 + self.registers + args.grid ** 2), args.width
        self.inp = nn.Sequential(nn.LayerNorm(cfg.hidden_size), nn.Linear(cfg.hidden_size, width))
        self.slot = nn.Parameter(torch.randn(tokens, width) * 0.02)
        self.joints, self.task = nn.Linear(len(joint_mean), width), nn.Embedding(tasks, width)
        self.query = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, 4, 4 * width, args.dropout, batch_first=True, norm_first=True)
        self.reader = nn.TransformerEncoder(layer, args.layers)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, bins))
        self.register_buffer("joint_mean", joint_mean)
        self.register_buffer("joint_std", joint_std)

    @torch.no_grad()
    def image_tokens(self, images: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) in [0, 1] -> (B, 1 + registers + grid^2, dim): class, registers, pooled patch grid."""
        x = F.interpolate(images, size=self.size, mode="bilinear", align_corners=False)
        mean, std = torch.tensor(IMAGENET_MEAN, device=x.device), torch.tensor(IMAGENET_STD, device=x.device)
        h = self.encoder(pixel_values=(x - mean[:, None, None]) / std[:, None, None]).last_hidden_state.float()
        head, patches = h[:, :1 + self.registers], h[:, 1 + self.registers:]
        grid = patches.transpose(1, 2).reshape(len(h), -1, self.size[0] // self.patch, self.size[1] // self.patch)
        return torch.cat([head, F.adaptive_avg_pool2d(grid, self.grid).flatten(2).transpose(1, 2)], 1)

    def forward(self, batch: dict) -> torch.Tensor:
        dev = self.query.device
        feats = torch.cat([self.image_tokens(batch[c].to(dev)) for c in CAMERAS], 1)
        x = self.inp(feats) + self.slot
        extra = torch.stack([self.joints(joints_norm(batch, self.joint_mean, self.joint_std)),
                             self.task(batch["task_index"].to(dev).long().view(-1))], 1)
        seq = torch.cat([self.query.expand(len(x), -1, -1), x, extra], 1)
        return self.out(self.reader(seq)[:, 0])


class GemmaProjector(nn.Module):
    """Gemma 3's multimodal projector (avg-pool the patch grid, RMSNorm, linear), new weights."""

    def __init__(self, vision_dim: int, text_dim: int, patches_per_side: int, eps: float):
        super().__init__()
        from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm

        self.grid = patches_per_side
        self.pool = nn.AvgPool2d(patches_per_side // int(GEMMA_TOKENS_PER_IMAGE ** 0.5))
        self.norm, self.proj = Gemma3RMSNorm(vision_dim, eps=eps), nn.Linear(vision_dim, text_dim, bias=False)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        b, _, d = patches.shape
        grid = patches.transpose(1, 2).reshape(b, d, self.grid, self.grid)
        return self.proj(self.norm(self.pool(grid).flatten(2).transpose(1, 2)))


class GemmaValue(ValueHead):
    def __init__(self, args, joint_mean: torch.Tensor, joint_std: torch.Tensor, tasks: int, bins: int):
        super().__init__()
        from transformers import AutoModelForImageTextToText, AutoTokenizer, Gemma3ForCausalLM

        mm = AutoModelForImageTextToText.from_pretrained(args.gemma_vision_from, torch_dtype=torch.bfloat16)
        self.vision = mm.model.vision_tower.eval().requires_grad_(False)
        del mm
        lm = Gemma3ForCausalLM.from_pretrained(args.gemma_backbone, torch_dtype=torch.float32)
        self.text, dim = lm.model, lm.config.hidden_size
        self.tokenizer = AutoTokenizer.from_pretrained(args.gemma_backbone)
        vcfg, self.size = self.vision.config, args.gemma_image_size
        self.projector = GemmaProjector(vcfg.hidden_size, dim, self.size // vcfg.patch_size, vcfg.layer_norm_eps)
        self.joints = nn.Linear(len(joint_mean), dim)
        self.query = nn.Parameter(torch.randn(dim) * 0.02)
        self.out = nn.Linear(dim, bins)
        self.register_buffer("joint_mean", joint_mean)
        self.register_buffer("joint_std", joint_std)

    def image_tokens(self, images: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(images, size=(self.size, self.size), mode="bilinear", align_corners=False)
        with torch.no_grad():
            patches = self.vision(pixel_values=((x - 0.5) / 0.5).to(torch.bfloat16), interpolate_pos_encoding=True).last_hidden_state
        return self.projector(patches.float())

    def forward(self, batch: dict) -> torch.Tensor:
        dev = self.query.device
        tok = self.tokenizer(list(batch["task"]), padding="max_length", max_length=TEXT_TOKENS, truncation=True,
                             padding_side="left", return_tensors="pt").to(dev)
        images = [self.image_tokens(batch[c].to(dev)) for c in CAMERAS]
        joints = self.joints(joints_norm(batch, self.joint_mean, self.joint_std))[:, None]
        seq = torch.cat([self.text.embed_tokens(tok["input_ids"]), *images, joints, self.query.expand(len(joints), 1, -1)], 1)
        ones = torch.ones(len(seq), seq.shape[1] - TEXT_TOKENS, device=dev, dtype=torch.long)
        mask = torch.cat([tok["attention_mask"], ones], 1)
        h = self.text(inputs_embeds=seq, attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp_min(0)).last_hidden_state
        return self.out(h[:, -1])


ENCODERS = {"dinov3": DinoValue, "gemma3": GemmaValue}
# reader parameters trained at --lr_backbone instead of --lr (the pretrained Gemma 3 text model)
BACKBONE_PREFIX = {"dinov3": None, "gemma3": "text."}
