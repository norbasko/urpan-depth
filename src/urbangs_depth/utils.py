from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def append_progress_note(path: Path, milestone: int, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = utc_now_iso()
    with path.open("a", encoding="utf-8") as f:
        f.write(f"- [{stamp}] M{milestone}: {text}\n")


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")


def ensure_exists(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {description}: {path}")


def list_images(root: Path, subdirs: Iterable[str], extensions: Iterable[str]) -> list[Path]:
    out: list[Path] = []
    ext_set = {e.lower() for e in extensions}
    for sub in subdirs:
        d = root / sub
        if not d.exists():
            continue
        for p in d.rglob("*"):
            if p.is_file() and p.suffix.lower() in ext_set:
                out.append(p)
    return sorted(out)
