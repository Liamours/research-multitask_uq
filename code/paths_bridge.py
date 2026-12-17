"""Resolve external project directories through the root PATHS.yaml private bridge.

Resolution order for locating the bridge file:
1. Environment variable WBBS_PATHS_FILE (if set).
2. Walk up from the supplied start path (default: this module's path) looking for PATHS.yaml (or PATHS.yml).
3. Walk up from the current working directory.

Every relative value in PATHS.yaml is resolved relative to the directory holding PATHS.yaml.
Raises FileNotFoundError, ValueError, or KeyError with a clear message if missing, malformed, or incomplete.
"""
from __future__ import annotations

import os
from pathlib import Path

REQUIRED_KEYS = (
    "datasets",
    "results",
    "literatures",
    "manuscripts",
    "repositories",
    "wiki",
    "logs",
    "archive",
)
BRIDGE_FILENAMES = ("PATHS.yaml", "PATHS.yml")


def find_paths_file(start: Path | None = None) -> Path:
    explicit = os.environ.get("WBBS_PATHS_FILE")
    if explicit:
        candidate = Path(explicit).expanduser().resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"WBBS_PATHS_FILE does not exist: {candidate}")
        return candidate
    roots = [start.resolve() if start is not None else Path(__file__).resolve(), Path.cwd().resolve()]
    seen: set[Path] = set()
    for origin in roots:
        for directory in (origin, *origin.parents):
            if directory in seen:
                continue
            seen.add(directory)
            for name in BRIDGE_FILENAMES:
                candidate = directory / name
                if candidate.is_file():
                    return candidate
    raise FileNotFoundError(
        "Could not locate PATHS.yaml (or PATHS.yml). Place PATHS.yaml at the project root "
        "or set WBBS_PATHS_FILE to its location."
    )


def load_paths(bridge: Path | None = None, start: Path | None = None) -> dict[str, Path]:
    """Parse PATHS.yaml, validate required keys, and return resolved Path objects including 'root'."""
    bridge_path = bridge.expanduser().resolve() if bridge is not None else find_paths_file(start)
    if not bridge_path.is_file():
        raise FileNotFoundError(f"Missing private path bridge: {bridge_path}")
    base = bridge_path.parent
    mapping: dict[str, Path] = {"root": base}
    for lineno, raw in enumerate(bridge_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise ValueError(f"Malformed line {lineno} in {bridge_path}: {raw!r}")
        key, value = (part.strip() for part in line.split(":", 1))
        if "#" in value:
            value = value.split("#", 1)[0].strip()
        value = value.strip("'\"")
        if not key or not value:
            raise ValueError(f"Empty key or value on line {lineno} in {bridge_path}: {raw!r}")
        target = Path(value).expanduser()
        mapping[key] = target.resolve() if target.is_absolute() else (base / target).resolve()
    missing = [key for key in REQUIRED_KEYS if key not in mapping]
    if missing:
        raise KeyError(f"Missing required keys in {bridge_path}: {', '.join(missing)}")
    return mapping


def resolve_path(target: str | Path, paths: dict[str, Path] | None = None) -> Path:
    """Resolve a path through PATHS.yaml when its first segment matches a configured root key."""
    path = Path(target)
    if path.is_absolute():
        return path
    resolved = paths if paths is not None else load_paths()
    parts = path.parts
    if parts and parts[0] in resolved and parts[0] != "root":
        return resolved[parts[0]].joinpath(*parts[1:])
    return resolved["root"] / path
