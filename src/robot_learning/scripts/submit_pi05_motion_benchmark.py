"""Plan or submit paired π0.5 jobs for the scored MuJoCo scenes."""

import argparse
import json
import math
import shlex
import subprocess
from pathlib import Path

from humanoid_mujoco_scenes import list_scenes, scene_success
from humanoid_robot_learning.recording.schema import ARM_SETS
from humanoid_robot_learning.sim.evaluate import ACTION_DIM, CONTROL_DT


LAUNCHER = Path(__file__).resolve().with_name("train_watcloud_residual_ppo.slurm")
OPTIONAL_ARGUMENTS = (
    "task", "arm_jitter_deg", "training_layout_count", "steps", "save_every", "motion_dense_fraction", "motion_reversal_damping",
    "development_seed", "eval_seed", "fresh_seed", "wrist_cost_per_cm", "joint_cost_per_rad",
)


def command(directory, scene, config, revision, wall_time):
    checkpoint = (directory / config["checkpoint"]).resolve()
    arms = config["arms"]
    dims = ACTION_DIM * len(ARM_SETS[arms])
    fps, max_seconds = config["fps"], config["max_seconds"]
    if type(fps) is not int or fps <= 0 or 1 / CONTROL_DT % fps:
        raise ValueError(f"{scene} fps must be a positive integer divisor of {1 / CONTROL_DT:g}")
    if not math.isfinite(max_seconds) or max_seconds < 1 / fps:
        raise ValueError(f"{scene} max_seconds must allow at least one control step")
    if not (checkpoint / "model.safetensors").is_file():
        raise ValueError(f"Missing model.safetensors in {checkpoint}")
    policy = json.loads((checkpoint / "config.json").read_text())
    if policy["type"] != "pi05":
        raise ValueError(f"Expected a π0.5 checkpoint in {checkpoint}")
    action = policy["output_features"]["action"]["shape"]
    state = policy["input_features"].get("observation.state", {}).get("shape")
    if action != [dims] or (state is not None and state != [dims]):
        raise ValueError(f"The {arms} arm layout requires {dims} values in the policy action and joint state")

    args = ["env", f"TRAIN_SIM_REVISION={revision}", "sbatch", "--parsable", f"--time={wall_time}", "--export=ALL",
            f"--job-name=pi05-motion-{scene}", str(LAUNCHER), str(checkpoint), "--benchmark-pair",
            "--scene", scene, "--arms", arms, "--fps", str(fps), "--max-seconds", str(max_seconds)]
    for key in OPTIONAL_ARGUMENTS:
        if key in config:
            args.extend((f"--{key.replace('_', '-')}", str(config[key])))
    run_options = ("benchmark_normal_run", "benchmark_rescore_run")
    if all(key in config for key in run_options):
        raise ValueError(f"{scene} must specify at most one benchmark run to reuse")
    for key in run_options:
        if key in config:
            args.extend((f"--{key.replace('_', '-')}", str((directory / config[key]).resolve())))
    if "motion_gains" in config:
        args.extend(("--motion-gains", *map(str, config["motion_gains"])))
    return args


def main():
    scenes = {name for name in list_scenes() if scene_success(name) is not None}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON mapping each scene to its checkpoint and benchmark settings")
    parser.add_argument("--scene", choices=sorted(scenes), action="append", help="Plan or submit just the selected scene")
    parser.add_argument("--time", default="08:00:00", help="SLURM time limit per scene")
    parser.add_argument("--submit", action="store_true", help="Submit jobs. Without this flag, print the commands.")
    args = parser.parse_args()
    try:
        manifest = json.loads(args.manifest.read_text())
        if not isinstance(manifest, dict) or not manifest:
            raise ValueError("Expected a nonempty JSON mapping of scene names")
        if unknown := manifest.keys() - scenes:
            raise ValueError(f"Unknown scenes: {', '.join(sorted(unknown))}")
        selected = sorted(set(args.scene or manifest))
        repo = LAUNCHER.parents[3]
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        commands = {
            scene: command(args.manifest.resolve().parent, scene, manifest[scene], revision, args.time)
            for scene in selected
        }
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))

    print(json.dumps({"sim_revision": revision, "missing_scenes": sorted(scenes - manifest.keys())}), flush=True)
    for scene, args_list in commands.items():
        if args.submit:
            job = subprocess.check_output(args_list, cwd=repo, text=True).strip()
            print(json.dumps({"scene": scene, "slurm_job": job}), flush=True)
        else:
            print(shlex.join(args_list))


if __name__ == "__main__":
    main()
