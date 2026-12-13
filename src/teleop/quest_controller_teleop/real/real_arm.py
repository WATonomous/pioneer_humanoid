

side, --live flag (default dry)                                 §11
load calibration + actuators (joint_config) → limits, active   §5, §11
driver = ControllerSceneDriver(... only that side ...); start_thread()   §10
spin rclpy in a thread; feedback → URDF-frame rad, timestamped §5, §10
wait for fresh feedback on every active joint                  §9
solver.set_teleop_limits(calibrated ∩ URDF; inactive pinned)   §4
cap IK speeds ≤ joint_command velocity_max                     §7
driver.reset({side: measured})       # your start_angles       §4, §6
gate checks → (live) Enter → SLOW → LIVE                       §11
loop @ fixed rate, monotonic dt:
    q_meas = latest feedback (stale → hold/abort)              §9
    driver.update({side: q_meas})                              §6
    q_cmd = driver.solve({side: q_meas}, dt)[side]             §4
    publish ArmPose(deg(q_cmd), gripper=driver.grippers[side]) §5
on exit: say clearly that the arm will sink after the timeout  §9