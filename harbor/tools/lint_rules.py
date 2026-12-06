"""Project rules that ruff and shellcheck do not check. Exit code 1 lists every breach.

    python3 harbor/tools/lint_rules.py

1. No explanatory # comments in code. Explanations go in docstrings; a script's usage goes in the
   comment block right under its shebang. Allowed: that block, shebangs, and tool directives
   (# noqa, # type:, # pragma:, # shellcheck). Covers Python, shell, Dockerfiles, TOML and YAML
   the repository tracks, except test fixtures.
2. Every shell script sets -u and pipefail.
"""
import io
from pathlib import Path
import subprocess
import sys
import tokenize

ROOT = Path(__file__).resolve().parents[1]
SKIP = ("tests/fixtures/",)
DIRECTIVES = ("# noqa", "# type:", "# pragma:", "# shellcheck")


def tracked():
    names = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.splitlines()
    return [name for name in names if not name.startswith(SKIP) and (ROOT / name).is_file()]


def kind(name):
    path = Path(name)
    if path.suffix == ".py":
        return "python"
    if path.suffix == ".sh":
        return "shell"
    if path.name.startswith("Dockerfile") or path.suffix in (".toml", ".yaml", ".yml"):
        return "config"
    if path.suffix == "" and (ROOT / name).read_bytes()[:2] == b"#!":
        first = (ROOT / name).read_text(errors="replace").split("\n", 1)[0]
        return "python" if "python" in first else "shell" if "sh" in first else None
    return None


def python_comments(text):
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.COMMENT:
            yield token.start[0], token.string


def leading_block_end(lines):
    """Index of the first line after the shebang and the comment block under it."""
    index = 1 if lines and lines[0].startswith("#!") else 0
    while index < len(lines) and lines[index].lstrip().startswith("#"):
        index += 1
    return index


def breaches(name):
    text = (ROOT / name).read_text(errors="replace")
    lines = text.splitlines()
    found = []
    what = kind(name)
    if what == "python":
        for number, comment in python_comments(text):
            if number == 1 and comment.startswith("#!"):
                continue
            if not comment.startswith(DIRECTIVES):
                found.append(f"{name}:{number}: explanatory comment; use a docstring: {comment[:60]}")
    elif what in ("shell", "config"):
        start = leading_block_end(lines) if what == "shell" else 0
        for number, line in enumerate(lines[start:], start + 1):
            stripped = line.strip()
            if stripped.startswith("#") and not stripped.startswith(("#!", *DIRECTIVES)):
                found.append(f"{name}:{number}: comment outside the usage block: {stripped[:60]}")
    if what == "shell":
        settings = [line for line in lines if line.startswith("set -")]
        if not any("u" in line.split()[1] and "pipefail" in line for line in settings):
            found.append(f"{name}: no 'set -u... -o pipefail' line")
    return found


def main():
    found = [breach for name in tracked() if kind(name) for breach in breaches(name)]
    for breach in found:
        print(breach)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
