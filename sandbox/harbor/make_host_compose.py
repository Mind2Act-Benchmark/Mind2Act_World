"""Write the compose file that carries what is specific to one host.

    python3 harbor/make_host_compose.py --gpu 5 --package /path/to/package > /somewhere/on/this/host/host.yaml
    harbor run --extra-docker-compose /somewhere/on/this/host/host.yaml ...

Three things cannot travel with a task package and are added to the simulator service here:
the GPU device, the host's NVIDIA driver libraries (this kind of host has no NVIDIA container
toolkit, so the libraries are bind-mounted one by one), and the data package, mounted at /data.
A data package is what make_task.py takes (see there); any of them is mounted the same way, so
a new one needs no new image.
The file names this host's paths, so it stays outside the task package and outside the
repository; another host generates its own. Inside the container the chosen GPU is the only
one, so it is index 0 there.

    python3 harbor/make_host_compose.py --compare mind2act-eval-run.sh

checks that every driver library that launch script binds is among this host's files. That
script is known to work on the machine this was written on.
"""
import argparse
import glob
import os
from pathlib import Path
import re
import sys

from make_task import is_package

LIBDIR = "/usr/lib/x86_64-linux-gnu"
LIBRARIES = ("libnvidia-*", "libcuda.so*", "libnvoptix.so*", "libGLX_nvidia.so*", "libEGL_nvidia.so*",
             "libGLESv2_nvidia.so*", "libcudadebugger.so*")
OTHER_FILES = ("/usr/bin/nvidia-smi", "/usr/share/nvidia")
DEVICES = ("/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools")


def driver_files():
    found = []
    for pattern in LIBRARIES:
        found += sorted(path for path in glob.glob(f"{LIBDIR}/{pattern}") if os.path.isfile(path))
    for path in OTHER_FILES:
        if not os.path.exists(path):
            raise SystemExit(f"missing on this host: {path} (is the NVIDIA driver installed?)")
        found.append(path)
    return found


def compose(gpu, package, *, nvidia_runtime=False, cache_root=None):
    if not is_package(package):
        raise SystemExit(f"{package} is not a data package: it needs code/mind2act_eval, "
                         "and INSTANCE-MAP.json, SCENES.json, or scene/")
    if nvidia_runtime:
        lines = [
            "# Specific to one host: NVIDIA Container Toolkit GPU reservation and the data package.",
            "# Written by harbor/make_host_compose.py; give it to Harbor with --extra-docker-compose.",
            "services:",
            "  simulator:",
            "    deploy:",
            "      resources:",
            "        reservations:",
            "          devices:",
            "            - driver: nvidia",
            f'              device_ids: ["{gpu}"]',
            "              capabilities: [gpu]",
            "    volumes:",
            f'      - "{package}:/data:ro"',
        ]
    else:
        devices = [f"/dev/nvidia{gpu}", *DEVICES]
        for device in devices:
            if not os.path.exists(device):
                raise SystemExit(f"missing device: {device}")
        lines = ["# Specific to one host: the GPU, this host's NVIDIA driver libraries, and the data package.",
                 "# Written by harbor/make_host_compose.py; give it to Harbor with --extra-docker-compose.",
                 "services:", "  simulator:", "    devices:"]
        lines += [f'      - "{device}:{device}"' for device in devices]
        lines.append("    volumes:")
        lines += [f'      - "{path}:{path}:ro"' for path in driver_files()]
        lines.append(f'      - "{package}:/data:ro"')
    if cache_root is not None:
        lines.append(f'      - "{cache_root}:/cache"')
        lines += ["    environment:", "      M2A_CACHE_ROOT: /cache"]
    return "\n".join(lines) + "\n"


def compare(script):
    """Every driver-library bind of a launch script must be among this host's files."""
    known = re.findall(r"^(/\S+?):\S+:\S+\s*$", Path(script).read_text(), flags=re.M)
    mine = set(driver_files())
    missing = sorted({path for path in known if path.startswith(LIBDIR) and path not in mine})
    print(f"{len(set(known))} binds in {script}; this host has {len(mine)} driver files to mount")
    for path in missing:
        print("  in the script but not mounted by this one:", path)
    return 1 if missing else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write the host-specific compose file for the simulator.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--gpu", type=int, help="host index of the GPU for the simulator")
    group.add_argument("--compare", type=Path, help="a launch script with driver binds, to compare against")
    parser.add_argument("--package", type=Path, help="the data package; needed with --gpu")
    parser.add_argument("--nvidia-runtime", action="store_true",
                        help="use NVIDIA Container Toolkit reservations instead of host driver library binds")
    parser.add_argument("--cache-root", type=Path,
                        help="optional host directory mounted at /cache and passed via M2A_CACHE_ROOT")
    args = parser.parse_args(argv)
    if args.gpu is not None and args.package is None:
        parser.error("--gpu needs --package")
    if args.compare is not None:
        return compare(args.compare)
    cache_root = args.cache_root.resolve() if args.cache_root is not None else None
    sys.stdout.write(compose(args.gpu, args.package.resolve(), nvidia_runtime=args.nvidia_runtime,
                             cache_root=cache_root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
