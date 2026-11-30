"""LeRobot training with our policies registered and optional MuJoCo checkpoint evaluation."""
import sys

from humanoid_robot_learning.policies import register
from humanoid_robot_learning.sim.checkpoint_eval import parse_checkpoint_eval


def main():
    register()
    from lerobot.scripts import lerobot_train

    suite, train_args = parse_checkpoint_eval(sys.argv[1:])
    if suite is None:
        lerobot_train.main()
        return

    argv = sys.argv
    publish_checkpoint = lerobot_train.update_last_checkpoint

    # LeRobot publishes the checkpoint on the main rank after saving the policy and training state.
    def publish_and_evaluate(checkpoint_dir):
        publish_checkpoint(checkpoint_dir)
        suite.evaluate(checkpoint_dir)

    try:
        sys.argv = [argv[0], *train_args]
        if getattr(lerobot_train, "_remote_target_in_argv", lambda: False)():
            raise SystemExit("Run humanoid_robot_learning.train directly on the worker for MuJoCo checkpoint evaluation.")
        suite.validate_scene()
        lerobot_train.update_last_checkpoint = publish_and_evaluate
        lerobot_train.main()
    finally:
        lerobot_train.update_last_checkpoint = publish_checkpoint
        sys.argv = argv


if __name__ == "__main__":
    main()
