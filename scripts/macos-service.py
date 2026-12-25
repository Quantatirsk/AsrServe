"""Install/disable only the isolated AsrServe v2 development LaunchAgent."""

import argparse
import os
import platform
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

LABEL = "com.asrserve.cohere.dev"
SOURCE = Path(__file__).resolve().parents[1]
ROOT = Path.home() / "Library/Application Support/AsrServe-v2-dev"
PLIST = Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist"


def configuration():
    return {
        "Label": LABEL,
        "WorkingDirectory": str(ROOT),
        "ProgramArguments": [str(ROOT / ".venv/bin/python"), str(ROOT / "start.py")],
        "EnvironmentVariables": {"HOST": "127.0.0.1", "PORT": "18003", "ASR_BACKEND": "mlx"},
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": 30,
        "StandardOutPath": str(ROOT / "logs/service.log"),
        "StandardErrorPath": str(ROOT / "logs/error.log"),
    }


def run(*cmd, **kwargs):
    subprocess.run(cmd, check=True, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("install", "disable", "show"))
    args = parser.parse_args()
    if args.action == "show":
        print(plistlib.dumps(configuration()).decode())
        return
    if sys.platform != "darwin" or platform.machine() != "arm64" or os.getuid() == 0:
        parser.error("Use a standard Apple Silicon login, without sudo")
    domain = f"gui/{os.getuid()}"
    target = f"{domain}/{LABEL}"
    loaded = (
        subprocess.run(["launchctl", "print", target], capture_output=True, check=False).returncode
        == 0
    )
    if args.action == "disable":
        run("launchctl", "disable", target)
        if loaded:
            run("launchctl", "bootout", target)
        return
    if loaded or SOURCE == ROOT:
        parser.error("Run disable before updating; install from the v2 source worktree")
    if not shutil.which("uv"):
        parser.error("uv required")
    sys.path.insert(0, str(SOURCE))
    from app.backends.assets import FILES, MODEL_DIR, verify

    verify(MODEL_DIR)
    os.umask(0o077)
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    for name in ("start.py", "pyproject.toml", "uv.lock"):
        shutil.copy2(SOURCE / name, ROOT / name)
    for name in ("app", "vendor/cohere_mlx"):
        shutil.copytree(
            SOURCE / name,
            ROOT / name,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    destination = ROOT / "models" / MODEL_DIR.name
    destination.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        run("/bin/cp", "-c", MODEL_DIR / name, destination / name)
    verify(destination)
    env = os.environ.copy()
    for name in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "PYTHONPATH"):
        env.pop(name, None)
    run("uv", "sync", "--frozen", "--no-dev", "--python", sys.executable, cwd=ROOT, env=env)
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    PLIST.write_bytes(plistlib.dumps(configuration()))
    run("plutil", "-lint", PLIST)
    run("launchctl", "enable", target)
    run("launchctl", "bootstrap", domain, PLIST)
    print(f"{LABEL}: http://127.0.0.1:18003/health · {ROOT / 'logs'}")


if __name__ == "__main__":
    main()
