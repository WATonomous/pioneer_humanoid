# PioneerNet

An RGB-D visual encoder for robot policies: a DINOv3 ViT-B/16 (86M parameters) distilled from DINOv2-S (colour) and
DeFM-S (depth), with real-photo backgrounds composited in during distillation. Use it **frozen**.

The current version is **v18** (Dec 2026): distilled on three tasks (peg insertion, drawer stow, zip tie) plus whole
real RGB-D frames, for 40k steps. It replaces v13 (peg insertion only, 20k steps), which is kept on the Hub for
reproducibility.

## Results (simulation, 8-DoF bimanual arm)

Every encoder frozen under the same policy (transformer BC, d_model 512, 30k steps), 3 policy seeds each, success rate
in % (mean, with the range over seeds for the headline numbers). Test layouts (seeds 7000+) are never used for demos
(seeds 0-159). Unseen environments are four simulated scenes no encoder or policy was trained in (living room,
warehouse, outdoors, kitchen), separate from the real photos used in distillation. Trials per encoder, over the 3 seeds:

| | Clean | Each shift | Each unseen environment | All 4 unseen environments |
|---|---|---|---|---|
| Peg insertion | 300 | 150 | 150 | 600 |
| Drawer stow | 150 | 90 | 90 | 360 |

**Peg insertion** (100 episodes clean, 50 per shift):

| | Clean | Lighting | Colour | Shadows | Clutter | Lens | Background | **Unseen environments (4)** |
|---|---|---|---|---|---|---|---|---|
| **PioneerNet v18** | 84 (83-85) | 79 | 73 | 59 | 68 | 53 | 40 | **68 (66-71)** |
| PioneerNet v13 | **87** (81-92) | **83** | 68 | **75** | **72** | 39 | 30 | 61 (51-74) |
| PioneerNet-B (v10) | 85 | 66 | **74** | 13 | 54 | **65** | **44** | 9 |
| DINOv3 ViT-B/16 (Pioneer-1's default) | 77 | 0 | 1 | 2 | 4 | 9 | 1 | 0 |

**Drawer stow** (put three blocks in a drawer; 50 episodes clean, 30 per shift):

| | Clean | Lighting | Colour | Colour off | Fog | Glare | Lens | Clutter | **Unseen environments (4)** |
|---|---|---|---|---|---|---|---|---|---|
| **PioneerNet v18** | **54** (40-64) | **50** | **63** | **59** | **53** | **44** | **27** | **21** | **8** |
| PioneerNet v13 | 18 (16-20) | 42 | 28 | 27 | 20 | 14 | 1 | 8 | 0 |
| DINOv3 ViT-B/16 | 50 (46-54) | 0 | 0 | - | 0 | 0 | 0 | 0 | 0 |

v18 matches v13 on peg insertion in the clean scene, is better and steadier in the unseen environments, and triples
it on drawer stow, where it equals DINOv3 in the clean scene and keeps working when the scene changes (DINOv3: 0 under
every shift). Its weak spot is hard shadows (59 vs v13's 75 on peg); drawer stow in unseen environments is still hard.
Drawer stow is in v18's distillation data, so the drawer numbers test a task it was distilled on; v13 never saw it.

Inside Pioneer-1 (a teammate's tests with v13, one run each, same policy weights, data and settings, Pioneer-1's stock
DINOv3 RGB encoder as the baseline): cube pick-and-place 11/12 vs 6/12 after 5,120 updates and 12/12 vs 8/12 after
6,144 (both saturate with more training), and drawer stow 30/50 vs 19/50 full-task success. Not yet tested: v18 inside
Pioneer-1, the real robot.

## Use

The weights (350 MB) are on the Hugging Face Hub at
[`spiffy106/pioneernet`](https://huggingface.co/spiffy106/pioneernet): `pioneernet_v18.pt` (current) and `pioneernet.pt` (v13).
`load_pioneernet` downloads them on first use and caches them in `~/.cache/huggingface`; no account or login is needed.

```bash
pip install torch "timm>=1.0" huggingface_hub
```

```python
from humanoid_robot_learning.vision.pioneernet import load_pioneernet

enc = load_pioneernet("hf:spiffy106/pioneernet/pioneernet_v18.pt", device="cuda")   # frozen, eval mode
cls, grid = enc.encode(rgb, depth)       # rgb (N, 3, H, W) in [0, 1]; depth (N, H, W) metres, 0 = no reading
# cls (N, 768); grid (N, 768, 16, 20)
tokens = enc.tokens(enc.preprocess(rgb, depth))   # (N, 5 + 320, 768): class + 4 registers + 16x20 patches
cls, grid = enc.encode(rgb, None)        # camera without depth: the depth input is blanked
```

To use a local copy instead (offline, or a checkpoint you trained), pass its path: `load_pioneernet("pioneernet.pt")`.
To fetch the file yourself: `hf download spiffy106/pioneernet pioneernet_v18.pt --local-dir .`.

- Input: any size; it is resized to 256x320 (4:3 sensors map onto it without distortion). Depth must be **metric**
  (float metres). The encoder converts it to DeFM's log encoding itself.
- Output layout matches a Hugging Face DINOv3 ViT's `last_hidden_state`: 1 class + 4 register tokens, then patches.
  The patch grid is **16x20, not square**.
- `depth=None` blanks the depth input (it saw that in 10% of training samples). Robustness to lighting and colour comes
  largely from depth, and RGB-only use is **not benchmarked**.
- Requirements: `torch`, `timm` (>= 1.0, for `vit_base_patch16_dinov3.lvd1689m`), `huggingface_hub` for `hf:` paths.
  The DINOv3 architecture is built locally: no gated download is needed to load a checkpoint.
- The checkpoint is not in git (see the Hub link above). Its loader checks the state dict loads exactly; the outputs
  were checked bit-identical to the benchmark code that produced the results above.

## Using it in Pioneer-1

Pioneer-1's vision encoder is swappable with one config value, `vision_name`; DINOv3 stays the default:

```bash
python -m humanoid_robot_learning.train --policy.type=pioneer1 ...                                  # DINOv3 (default)
python -m humanoid_robot_learning.train --policy.type=pioneer1 --policy.vision_name=pioneernet ...  # PioneerNet v18 from the Hub
python -m humanoid_robot_learning.train --policy.type=pioneer1 --policy.vision_name=pioneernet:hf:spiffy106/pioneernet/pioneernet.pt ...  # v13
python -m humanoid_robot_learning.train --policy.type=pioneer1 --policy.vision_name=pioneernet:/path/to/checkpoint.pt ...               # local
```

`VisionEncoder` (in `policies/pioneer1/modeling_pioneer1.py`) handles the differences, so nothing else changes:

- **Frozen.** PioneerNet's weights never train and it stays in eval mode; `vision_lr_scale` and the encoder's
  optimizer group only apply to Hugging Face encoders.
- **256x320 input.** Frames are resized (and, in training, randomly cropped) to 256x320 with the matching aspect ratio;
  `image_size` / `full_image_size` only apply to Hugging Face encoders.
- **Non-square grid.** The wrist cameras' patch pooling uses the real 16x20 grid, not `math.isqrt`.
- **Same token layout** as DINOv3 (1 class + 4 register tokens, then patches), so the projection, context and saved
  checkpoints work as before.

Not done yet: **depth.** Pioneer-1 passes colour only, so PioneerNet runs with its depth input blanked, and colour-only
PioneerNet is not benchmarked. Pioneer-1's datasets have no metric depth today (`sim_recorder.py` saves depth only as an
8-bit preview video); once they record float depth per camera, `VisionEncoder.forward(images, depth)` already accepts it.
Depth must get the same crop and rotation as the RGB (nearest interpolation, 0 = no reading), and no colour jitter.

## How it was trained (`training/`)

`training/` is a verbatim snapshot of the benchmark code that produced v13 and v18 (research code, not a library). Two
changes: the repo root and the data directory are found from the package location, and outputs go to
`$PIONEERNET_WORK` (default `~/pioneernet_work`, outside the repo).

Recipe: the student sees a corrupted RGB-D frame, the frozen teachers the clean one. Student = DINOv3 ViT-B/16 plus a
zero-initialised depth patch embedding (so step 0 is exactly DINOv3 on RGB). Losses: match DINOv2-S patch and class
features from the colour path, DeFM-S features from the depth path, and a small geometry head (peg / hole positions).
Corruptions: photometric jitter (no hue mixing, so object colours keep their identity), depth sensor noise, camera
jitter, colour blanked in 30% / depth in 10% of samples (depth patch embedding at 10x the learning rate), and **real
photos composited into the background**: in 60% of samples the background pixels become a random real RGB-D frame
(TUM, NYU, SUN RGB-D), in 50% the table gets a real photo texture. That last step is what makes it work in new scenes
(B2a, the same recipe without it: 1% in the unseen environments; v13: 61%).

v18 adds two things to v13's recipe: the drawer stow and zip tie scenes (with their own background masks), and
`--real_mix 0.25`: a quarter of every batch is a whole real RGB-D frame that gets only the nuisance corruptions
(photometric, depth noise, modality dropout) and no background swap, so the student also matches the teachers on real
scenes. With three tasks to cover it needs twice the steps: the same data at 20k steps (v17) lost peg robustness
(unseen environments 44). Swapping the colour teacher for DINOv3-B itself (v16) cost peg precision (unseen 37).

Data and code it was run on:
- Simulator: this repo at commit `ca66cb70` (later commits changed `TeleopSim` and the gripper). Check it out as a git
  worktree and set `BENCH_SRC=<worktree>/src`.
- Robot: `BENCH_ROBOT=8dof` (both arms of `pioneer_bimanual_arm_8dof`), scenes `peg_insert`, `drawer_stow`, `zip_tie`.
- Real backgrounds: 15 TUM RGB-D sequences (freiburg1 360 / desk / desk2 / plant / room / teddy, freiburg2 desk /
  pioneer_360, freiburg3 cabinet / large_cabinet / long_office_household / nostructure_texture_near_withloop /
  structure_texture_far / structure_texture_near / teddy), 12 NYU Depth v2 shards (`sayakpaul/nyu_depth_v2`, train
  000000-000011, every 3rd frame) and SUN RGB-D (`SUNRGBD.zip`), each converted to 320x240 npz with `training/real_rgbd/`.
- Teachers: `timm` DINOv2 (`vit_small_patch14_dinov2.lvd142m`) and DeFM (`pip install defm`, `defm_vit_s14`).

What v18 was distilled on (each simulated frame has a chest-camera and a wrist-camera image):

| Source | Episodes / files | Frames used |
|---|---|---|
| peg_insert, clean + camera-jittered (every 2nd image) | 144 + 144 layouts | 28,020 |
| drawer_stow (every 4th image) | 133 layouts | 15,229 |
| zip_tie (every 2nd image) | 160 layouts | 8,530 |
| TUM RGB-D (real) | 15 sequences, 10,116 frames | 1,829 |
| NYU Depth v2 (real) | 12 shards, 23,794 frames | 4,302 |
| SUN RGB-D (real) | 10,335 frames | 1,869 |

The 8,000 real frames (`--bg_n 8000`) are sampled in proportion from the 44,245 converted ones; they serve as swapped-in
backgrounds (`--bg_p 0.6`, `--table_p 0.5`) and, for v18, as whole training frames (`--real_mix 0.25`). v13 used
the same 8,000 real frames and only the peg_insert rows.

```bash
cd src/robot_learning/humanoid_robot_learning/vision/pioneernet/training
export BENCH_ROBOT=8dof BENCH_SRC=<worktree at ca66cb70>/src PIONEERNET_WORK=~/pioneernet_work
R=$PIONEERNET_WORK/real_rgbd
# 1. simulated demos (160 layouts), the same layouts with camera jitter, and per-pixel background / table masks
python gen_data.py --split train --seeds 0:160 --workers 10
python gen_data.py --split train_camjit --seeds 0:160 --variants camjit --workers 10
python gen_data.py --split train --seeds 0:160 --masks
python gen_data.py --split train_camjit --seeds 0:160 --masks
for S in drawer_stow zip_tie; do   # v18: the other two tasks, clean demos + masks
  BENCH_SCENE=$S python gen_data.py --split train --seeds 0:160 --workers 10
  BENCH_SCENE=$S python gen_data.py --split train --seeds 0:160 --masks
done
# 2. real RGB-D frames for the backgrounds
python -I real_rgbd/convert_tum.py <TUM sequences dir> $R/tum_320x240.npz --every 2
curl -sL <NYU shard url> | python -I real_rgbd/convert_nyu.py $R/nyu/train-000000.npz --every 3   # x12 shards
python -I real_rgbd/convert_sun.py SUNRGBD.zip $R/sun_320x240.npz
# 3. distil v18 (~5.2 h on an RTX 5070 Ti with a 16 GB GPU, ~50 GB RAM; checkpoints to resume every 5000 steps)
python distill.py --rgb_teacher dinov2_s14 --depth_teacher defm_s14 --backbone dinov3_vitb16 --steps 40000 --bs 64 \
  --lr 1e-4 --moddrop_rgb 0.3 --moddrop_depth 0.1 --depth_lr_mult 10 --hw 256 320 --geo 1.0 --cam_aug train_camjit \
  --hue_mix 0 --scene_keep_clean --bg_real "$R/tum_320x240.npz,$R/nyu/train-*.npz,$R/sun_320x240.npz" --bg_n 8000 \
  --bg_p 0.6 --table_p 0.5 --extra_scenes zip_tie:2,drawer_stow:4 --real_mix 0.25 \
  --out $PIONEERNET_WORK/results_8dof/pioneernet_v18.pt
# v13: the same with --steps 20000 and without --extra_scenes / --real_mix (peg_insert only, ~3.3 h)
```

Ablations worth knowing (same policy, 1 seed unless noted): PioneerNet-B's large teachers with the same additions (v14)
were worse on lighting (52) and unseen environments (41); adding synthetic box/panel scene corruption on top of the
real backgrounds (v15) was worse almost everywhere (unseen environments 27).
