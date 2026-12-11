import sys
import argparse
import rclpy
from roundtrip import cosine, profile_time

class Roundtrip(Node):
    


class Stop(Exception):
    pass 

def calculate_velocity():
    return



def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--offset", help="degrees RELATIVE to the current pose, one per slot "
                                            "(arm, seven: shoulder p,r,y, elbow p,y, wrist p,y; leg, "
                                            "six: hip p,r,y, knee p, ankle p,r); with --side both, "
                                            "the left side's then the right's")
    where.add_argument("--side", choices=["left", "right"], help="arm side")
    where.add_argument("--duration", type=float, default=0.0,
                        help="seconds for each ramp: a minimum by default (stretched to respect "
                             "--vel); exact with --exercise-limits (required there)")
    args = ap.parse_args(argv)

    try:

        # pseudocode
        find arm actuators.yaml
        id = the gripper id of the selected side
        vmax = max velocity
        max_error = max tracking error

        rclpy.init()
        check that joint command is running
        velocity = calculate_velocity()
        validate that velocity is below gripper arm_actuators profile max velocity 
        time = profile_time()

        state = {"phase": "hold", "t0": time.monotonic(), "from": list(origin),
                        "to": list(origin), "dur": args.hold, "pose": list(origin),
                        "seed_checked": False}
        while True:
            alpha = elapsed / dur
            s = cosine(alpha)
            pose = from + (t - from) * s
            measured = fetch feedback
            setpoint = fetch setpoint from joint command
            if (abs(measured-setpoint>tracking_error))
                switch to failing state

            if (alpha >=1):
                switch to going down hold

    except:

    finally:


    return

if __name__ == "__main__":
    sys.exit(main())