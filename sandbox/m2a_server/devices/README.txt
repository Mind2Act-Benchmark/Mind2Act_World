Devices

Python module: device_sdk

get_spec(): return the public protocol specification, including task instruction,
  version, rates, cameras, joint bounds, max trajectory rows, world coordinate
  conventions, camera_calibration (RGB only, no depth), and devices manifest.
  Does not advance simulated time.
  camera_calibration.<name> (for head, left_wrist, right_wrist) contains:
    resolution: [width, height]
    intrinsic_cv: 3x3 OpenCV pinhole matrix K (u = fx*X/Z + cx, v = fy*Y/Z + cy)
    extrinsic_cv: 3x4 world-to-camera OpenCV matrix [R | t] at the current pose
      (p_cam = extrinsic_cv @ [x, y, z, 1]; OpenCV axes: +x right, +y down, +z forward)
    cam2world_gl: 4x4 OpenGL/USD camera-to-world transform
    mount: {"type": "static"} for head; {"type": "link", "arm": "left"|"right",
      "parent_link": "link6", "link_T_cam_cv": 4x4} for wrist cameras, so for
      any link6 pose world_T_cam_cv = world_T_link6 @ link_T_cam_cv.

Camera(name): head, left_wrist, right_wrist.
  capture(path): save the current RGB image as PNG (no depth images).

Arm(side): left or right.
  get_state(): one robot observation, including both arms' measured joints,
    gripper openings, base poses, end-effector poses, and commanded targets.
  get_joint_positions(): six measured joint angles, radians.
  get_gripper_pos(): measured opening, 0 closed, 1 open.
  get_ee_pose(): measured link6 (flange) pose in world coordinates.
    Layout [x,y,z,qw,qx,qy,qz], metres, quaternion wxyz. World is right handed,
    z up. The robot base poses use the same frame. link6 is not the fingertip.
  kinematics(): local Kinematics instance using this arm's measured base pose.
  set_joint_positions(positions, duration=1.0): six absolute joint targets;
    smoothstep joint interpolation over duration seconds, blocking to completion.
  set_gripper_pos(position, duration=0.5): normalized jaw command, 0 closed,
    1 open. A closing jaw may stop at an object while its command stays closed.
  execute_joint_trajectory(positions, gripper=None): explicit (T,6) joint targets,
    at 30 Hz, 1 <= T <= 300. Omitted gripper retains the last commanded target.

DualArm():
  set_joint_positions(left, right, duration=1.0): synchronized six targets per arm.
  set_gripper_positions(left, right, duration=0.5): synchronized jaw commands.
  execute_joint_trajectory(positions, grippers=None): (T,12), left six then right
    six. Optional grippers is [left,right], constant over this chunk.

Execution
  The simulator exposes a single motion endpoint, POST /robot/trajectory, which
  executes 1..300 caller-supplied 30 Hz target rows without server-side
  interpolation. Convenience helpers set_joint_positions() and set_gripper_pos()
  expand smoothstep 30 Hz rows locally in device_sdk.py before posting them.
  The native controller interpolates adjacent 30 Hz control rows at 120 Hz.
  Commands are joint position targets, not teleportation or guarantees of
  achieved position. Movement and contact can be inspected through RGB,
  measured joints and measured flange poses.
  Joint range is [-2*pi,2*pi] radians; gripper range is [0,1]; at most 300 rows
  (10 s at 30 Hz) per call. Unspecified actuators retain their last command.
  Calls block until completion. Reads and local calculations do not advance
  simulated time. Device errors raise RuntimeError.

Local kinematics: robot_kinematics.py
  All helper source files are available in /opt/devices and can be inspected,
  copied or edited. numpy and scipy are installed; you may install other tools.
  Kinematics(side, base_pose).fk(q): world link6 pose for six joint radians.
  .ik(pose, seed=q): returns a dict with keys q, pose, ok, position_error_m,
    rotation_error_rad, max_joint_delta_rad, optimizer_success, message,
    evaluations, collision_checked=False.
    It runs scipy least_squares locally. It does not move the robot. The seed,
    bounds, tolerances, rotation_weight and max_evaluations are caller-controlled.
    There is no implicit alternate-seed search, obstacle avoidance or retry.
    Check max_joint_delta_rad on large moves to detect joint flips before moving.
  interpolate_joints(start, goal, steps, smooth=True): editable array of joint
    waypoints; inspect or modify it before execute_joint_trajectory().
    Interpolation is in joint space, not a straight Cartesian path.

Robot model
  robot-model/X5A.urdf: public X5 robot kinematic chain, joint axes, link
    transforms, inertias and URDF limits. This is the benchmark's public robot
    description, not a manufacturer's hardware SDK. URDF limits and the command
    envelope are listed separately in Kinematics.
  All public client files (README.txt, device_sdk.py, public_fk.py,
    robot_kinematics.py, robot-model/X5A.urdf, robot-model/PROVENANCE.txt) can
    also be fetched directly from the simulator over HTTP via
    GET /devices.tar.gz (~10 KB) without pre-mounting a fixed directory in the
    agent container.
  Flange positions are measured by the simulator; FK is an ideal rigid-chain
    model. Compare the measured pose with the predicted pose after execution.

Command-line interface: python3 -m device_sdk
  Zero-dependency CLI over the same device HTTP API (uses ROBOT_DEVICE_URL and M2A_TOKEN):
    python3 -m device_sdk health
    python3 -m device_sdk spec
    python3 -m device_sdk state
    python3 -m device_sdk camera head head.png
    python3 -m device_sdk command --arm left --positions 0,0,0,0,0,0 --duration 1.0
    python3 -m device_sdk command --arm left --gripper 0.0 --duration 0.5
    python3 -m device_sdk trajectory --arm left --file traj.json
