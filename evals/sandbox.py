"""Runs generated Python code against tests, only inside a locked container: no network, no files, few resources."""

import re
import shutil
import subprocess
import uuid

IMAGE = "python:3.12-alpine"
SECONDS = 30
_BLOCK = re.compile(r"^```(?:python|py)[^\n]*\n(.*?)^```", re.DOTALL | re.MULTILINE)


def is_available() -> bool:
    """Docker works and the image is there. Nothing is downloaded silently in the middle of a run."""
    if shutil.which("docker") is None:
        return False
    try:
        found = subprocess.run(
            ["docker", "image", "inspect", IMAGE], check=False, capture_output=True, timeout=15
        )
    except subprocess.TimeoutExpired:
        return False
    return found.returncode == 0


def code_with(answer: str, name: str) -> str | None:
    """The first Python block that defines the function."""
    return next((c for c in _BLOCK.findall(answer) if re.search(rf"^def {name}\(", c, re.MULTILINE)), None)


def run(code: str, tests: str) -> str | None:
    """The problem, or None if all tests pass."""
    name = f"eval-{uuid.uuid4().hex[:12]}"
    command = [
        "docker", "run", "--rm", "-i", "--name", name, "--pull", "never",
        "--network", "none", "--read-only", "--tmpfs", "/tmp:size=16m",
        "--memory", "128m", "--memory-swap", "128m", "--cpus", "0.5", "--pids-limit", "32",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "65534:65534",
        "-w", "/tmp", IMAGE, "python", "-I", "-",
    ]  # fmt: skip
    # A module with another name than __main__, so the answer's own start code does not run.
    program = f"""
import sys, types
module = types.ModuleType("answer")
sys.modules["answer"] = module
exec(compile({code!r}, "answer", "exec"), module.__dict__)
exec(compile({tests!r}, "tests", "exec"), module.__dict__)
print("ALL TESTS PASSED")
"""
    try:
        done = subprocess.run(
            command, input=program.encode(), check=False, capture_output=True, timeout=SECONDS
        )
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], check=False, capture_output=True)
        return "the code took too long"
    if done.returncode == 0 and done.stdout.rstrip().endswith(b"ALL TESTS PASSED"):
        return None
    lines = done.stderr.decode(errors="replace").strip().splitlines()
    return f"the tests failed: {lines[-1][:200] if lines else 'no output'}"
