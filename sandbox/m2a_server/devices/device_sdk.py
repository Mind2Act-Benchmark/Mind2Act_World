"""Camera acquisition, dual-arm position control, and zero-dependency CLI.

Python SDK:
    from device_sdk import Arm, Camera, DualArm, get_spec

CLI:
    python3 -m device_sdk health
    python3 -m device_sdk spec
    python3 -m device_sdk state
    python3 -m device_sdk camera head head.png
    python3 -m device_sdk command --arm left --positions 0,0,0,0,0,0 --duration 1.0
    python3 -m device_sdk command --arm left --gripper 0.0 --duration 0.5
    python3 -m device_sdk trajectory --arm left --file traj.json
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request

_BASE = os.environ.get('ROBOT_DEVICE_URL', os.environ.get('M2A_URL', 'http://simulator:8765')).rstrip('/')
_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_CONTROL_HZ = 30.0
_MAX_TRAJECTORY_ROWS = 300


def _smoothstep_rows(start, goal, duration):
    """Expand a point-to-point move into 30 Hz smoothstep rows locally."""
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration):
        raise ValueError('duration must be a finite number')
    if not (1.0 / _CONTROL_HZ) <= float(duration) <= 10.0:
        raise ValueError('duration must be within [1/30, 10] seconds')
    steps = max(1, min(_MAX_TRAJECTORY_ROWS, round(float(duration) * _CONTROL_HZ)))
    if steps == 1:
        return [[float(v) for v in goal]]
    rows = []
    for idx in range(steps):
        t = (idx + 1) / steps
        s = 3.0 * t * t - 2.0 * t * t * t
        rows.append([float(a) + (float(b) - float(a)) * s for a, b in zip(start, goal, strict=True)])
    return rows


def _request(path, body=None, binary=False):
    data = None if body is None else json.dumps(body, allow_nan=False).encode()
    headers = {'Content-Type': 'application/json'}
    token = os.environ.get('M2A_TOKEN', '')
    if token:
        headers['Authorization'] = 'Bearer ' + token
    request = urllib.request.Request(_BASE + path, data=data, headers=headers)
    try:
        with _HTTP.open(request, timeout=660) as response:
            return response.read() if binary else json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError('device request failed: HTTP ' + str(exc.code)) from None


def get_spec():
    """Return the public device protocol specification (rates, cameras, bounds)."""
    return _request('/spec')


class Camera:
    """name: head, left_wrist or right_wrist."""
    def __init__(self, name):
        if name not in ('head', 'left_wrist', 'right_wrist'):
            raise ValueError('unknown camera')
        self.name = name

    def capture(self, path):
        """Write the current camera image to a PNG file and return its path."""
        data = _request('/camera/' + self.name, binary=True)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return str(target)


class Arm:
    """side: left or right. Joint angles use radians; gripper: 0 closed, 1 open."""
    def __init__(self, side):
        if side not in ('left', 'right'):
            raise ValueError('unknown arm')
        self.side = side

    def get_joint_positions(self):
        return _request('/robot/state')[self.side + '_arm']

    def get_state(self):
        """One synchronized public robot observation (both arms)."""
        return _request('/robot/state')

    def get_ee_pose(self):
        """Measured link6/flange world [x,y,z,qw,qx,qy,qz]; metres, wxyz."""
        return self.get_state()[self.side + '_ee_pose']

    def kinematics(self):
        """Return the editable local FK/IK model; does not solve or move."""
        from robot_kinematics import Kinematics
        return Kinematics(self.side, self.get_state()[self.side + '_base_pose'])

    def execute_joint_trajectory(self, positions, gripper=None):
        """Execute caller-supplied six-joint rows, one per 1/30 simulated second.

        No IK, path planning or collision avoidance. At most 300 rows per call.
        Omitted gripper keeps its last commanded target, including while grasping.
        gripper may be a constant float or a per-row list matching len(positions).
        """
        body = {'arm': self.side, 'positions': [list(row) for row in positions]}
        if gripper is not None:
            body['gripper'] = list(gripper) if isinstance(gripper, (list, tuple)) else gripper
        return _request('/robot/trajectory', body)

    def get_gripper_pos(self):
        return _request('/robot/state')[self.side + '_gripper']

    def set_joint_positions(self, positions, duration=1.0):
        """Smoothstep six joint targets locally at 30 Hz and send via /robot/trajectory."""
        goal = list(positions)
        if len(goal) != 6:
            raise ValueError('positions must have six joint targets')
        rows = _smoothstep_rows(self.get_joint_positions(), goal, duration)
        return _request('/robot/trajectory', {'arm': self.side, 'positions': rows})

    def set_gripper_pos(self, position, duration=0.5):
        """Smoothstep the normalized gripper target locally at 30 Hz and send via /robot/trajectory."""
        start = [self.get_state()[self.side + '_gripper_command']]
        g_rows = [row[0] for row in _smoothstep_rows(start, [position], duration)]
        return _request('/robot/trajectory', {'arm': self.side, 'gripper': g_rows})


class DualArm:
    """Send synchronized 30 Hz trajectory targets for both arms."""
    def set_joint_positions(self, left, right, duration=1.0):
        left, right = list(left), list(right)
        if len(left) != 6 or len(right) != 6:
            raise ValueError('each arm requires six joint positions')
        st = Arm('left').get_state()
        rows = _smoothstep_rows(list(st['left_arm']) + list(st['right_arm']), left + right, duration)
        return _request('/robot/trajectory', {'arm': 'both', 'positions': rows})

    def set_gripper_positions(self, left, right, duration=0.5):
        st = Arm('left').get_state()
        start = [st['left_gripper_command'], st['right_gripper_command']]
        g_rows = _smoothstep_rows(start, [left, right], duration)
        return _request('/robot/trajectory', {'arm': 'both', 'gripper': g_rows})

    def execute_joint_trajectory(self, positions, grippers=None):
        """Rows contain left six then right six joint radians, at 30 Hz."""
        body = {'arm': 'both', 'positions': [list(row) for row in positions]}
        if grippers is not None:
            body['gripper'] = [list(g) if isinstance(g, (list, tuple)) else g for g in grippers]
        return _request('/robot/trajectory', body)


def _parse_floats(text):
    try:
        return [float(part.strip()) for part in text.split(',') if part.strip()]
    except ValueError as exc:
        raise ValueError(f'invalid float list: {text}') from exc


def _cli_health(_args):
    req = urllib.request.Request(_BASE + '/healthz')
    try:
        with _HTTP.open(req, timeout=10) as resp:
            return json.load(resp), 0
    except urllib.error.HTTPError as exc:
        body = exc.read().decode('utf-8', errors='replace')
        try:
            return json.loads(body), 1
        except ValueError:
            return {'ready': False, 'status': exc.code}, 1


def _cli_command(args):
    if args.positions is None and args.gripper is None:
        raise ValueError('provide --positions and/or --gripper')
    st = Arm('left').get_state()
    body = {'arm': args.arm}
    if args.positions is not None:
        vals = _parse_floats(args.positions)
        expected = 12 if args.arm == 'both' else 6
        if len(vals) != expected:
            raise ValueError(f'--positions expects {expected} value(s) for --arm {args.arm}')
        start = list(st['left_arm']) + list(st['right_arm']) if args.arm == 'both' else list(st[args.arm + '_arm'])
        body['positions'] = _smoothstep_rows(start, vals, args.duration)
    if args.gripper is not None:
        vals = _parse_floats(args.gripper)
        expected = 2 if args.arm == 'both' else 1
        if len(vals) != expected:
            raise ValueError(f'--gripper expects {expected} value(s) for --arm {args.arm}')
        if args.arm == 'both':
            start_g = [st['left_gripper_command'], st['right_gripper_command']]
            body['gripper'] = _smoothstep_rows(start_g, vals, args.duration)
        else:
            start_g = [st[args.arm + '_gripper_command']]
            body['gripper'] = [row[0] for row in _smoothstep_rows(start_g, vals, args.duration)]
    return _request('/robot/trajectory', body), 0


def _cli_trajectory(args):
    rows = json.loads(Path(args.file).read_text(encoding='utf-8'))
    if args.arm == 'both':
        grippers = _parse_floats(args.gripper) if args.gripper is not None else None
        return DualArm().execute_joint_trajectory(rows, grippers=grippers), 0
    gripper = float(args.gripper) if args.gripper is not None else None
    return Arm(args.arm).execute_joint_trajectory(rows, gripper=gripper), 0


def main(argv=None):
    """Run device_sdk as a zero-dependency CLI."""
    parser = argparse.ArgumentParser(prog='device_sdk', description='CLI for the Mind2Act device HTTP API.')
    sub = parser.add_subparsers(dest='cmd', required=True)
    sub.add_parser('health', help='check GET /healthz readiness')
    sub.add_parser('spec', help='read GET /spec public protocol metadata')
    sub.add_parser('state', help='read GET /robot/state')

    cam = sub.add_parser('camera', help='capture PNG from head, left_wrist, or right_wrist')
    cam.add_argument('name', choices=('head', 'left_wrist', 'right_wrist'))
    cam.add_argument('output', help='destination PNG path')

    cmd = sub.add_parser('command', help='locally smoothstep a target and send POST /robot/trajectory')
    cmd.add_argument('--arm', required=True, choices=('left', 'right', 'both'))
    cmd.add_argument('--positions', help='comma-separated joint radians (6 for single arm, 12 for both)')
    cmd.add_argument('--gripper', help='normalized gripper target (1 value for single arm, 2 for both)')
    cmd.add_argument('--duration', type=float, default=1.0)

    traj = sub.add_parser('trajectory', help='send POST /robot/trajectory from a JSON file of 30 Hz rows')
    traj.add_argument('--arm', required=True, choices=('left', 'right', 'both'))
    traj.add_argument('--file', required=True, help='JSON file containing a list of 6- or 12-float rows')
    traj.add_argument('--gripper', help='optional constant gripper target (1 value for single arm, 2 for both)')

    args = parser.parse_args(argv)
    handlers = {
        'health': _cli_health,
        'spec': lambda _a: (get_spec(), 0),
        'state': lambda _a: (Arm('left').get_state(), 0),
        'camera': lambda a: ({'camera': a.name, 'path': Camera(a.name).capture(a.output)}, 0),
        'command': _cli_command,
        'trajectory': _cli_trajectory,
    }
    try:
        payload, code = handlers[args.cmd](args)
    except Exception as exc:
        print(json.dumps({'ok': False, 'error': str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(payload))
    return code


if __name__ == '__main__':
    sys.exit(main())
