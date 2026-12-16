"""Acquire the official shared Kit cache lease when M2A_CACHE_ROOT is set, then exec the command."""
import os
from pathlib import Path
import sys


def exec_with_cache(output_dir, command):
    """Hold a shared active-use lease across execvp when mind2act_eval supports node_cache."""
    if not command:
        raise SystemExit("usage: launch_with_cache.py <output_dir> -- <command...>")
    if os.environ.get("M2A_CACHE_ROOT"):
        try:
            from mind2act_eval import episode_storage
        except ImportError:
            episode_storage = None
        node_cache = getattr(episode_storage, "node_cache", None)
        cache_use_lock = getattr(episode_storage, "cache_use_lock", None)
        if callable(node_cache) and callable(cache_use_lock):
            cache = node_cache(Path(output_dir).resolve())
            with cache_use_lock(cache) as fd:
                os.set_inheritable(fd, True)
                os.environ["MIND2ACT_EVAL_NODE_CACHE"] = str(cache)
                os.environ["MIND2ACT_EVAL_CACHE_LOCK_FD"] = str(fd)
                os.environ["CUDA_CACHE_PATH"] = str(cache / "cuda")
                os.execvp(command[0], command)
    os.execvp(command[0], command)


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) < 3 or args[1] != "--":
        raise SystemExit("usage: launch_with_cache.py <output_dir> -- <command...>")
    exec_with_cache(args[0], args[2:])


if __name__ == "__main__":
    main()
