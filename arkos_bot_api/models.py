"""Official Arkos model registry and GitHub Releases downloader with SHA256 verification."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import sys
import urllib.request
from typing import Optional

GITHUB_REPO = "1571379714-creator/arkos-arknova-ai"
REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    release_tag: str
    filename: str
    sha256: str
    subdir: str
    max_seats: int
    description: str

    @property
    def download_url(self) -> str:
        return f"https://github.com/{GITHUB_REPO}/releases/download/{self.release_tag}/{self.filename}"


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "1.9-universal": ModelSpec(
        alias="1.9-universal",
        release_tag="arkos-1.9-universal",
        filename="arkos_1.9_universal_600m.pt",
        sha256="a3c7a73d45f8e1f2ef9c9b4f9cc2087ad75c2fd8d698dceaf90980be9ee39baa",
        subdir="arkos-1.9",
        max_seats=4,
        description="Arkos 1.9 Universal 600M (2P/3P/4P x Base/Marine x 25 maps, V_obs zero-leak)",
    ),
    "1.8-omni-3b": ModelSpec(
        alias="1.8-omni-3b",
        release_tag="arkos-1.8",
        filename="arkos_1.8_omni_3b.pt",
        sha256="6c2cc000b735",
        subdir="arkos-1.8",
        max_seats=2,
        description="Arkos 1.8 Omni 3B (2P Marine Draft 10-map universal base, M4 10.9M, V_obs)",
    ),
    "1.8-map0-3b": ModelSpec(
        alias="1.8-map0-3b",
        release_tag="arkos-1.8",
        filename="arkos_1.8_map0_3b.pt",
        sha256="1159df04e4f7",
        subdir="arkos-1.8",
        max_seats=2,
        description="Arkos 1.8 Map0 3B (2P Marine Draft map0 champion, M3v3 6.0M, V_obs)",
    ),
    "1.8-map0-pro-1b": ModelSpec(
        alias="1.8-map0-pro-1b",
        release_tag="arkos-1.8",
        filename="arkos_1.8_map0_pro_1b.pt",
        sha256="8c5478b86563",
        subdir="arkos-1.8",
        max_seats=2,
        description="Arkos 1.8 Map0-Pro 1B (2P Marine Draft map0 M4 specialist, V_obs)",
    ),
    "1.8-mapa-pro-1b": ModelSpec(
        alias="1.8-mapa-pro-1b",
        release_tag="arkos-1.8",
        filename="arkos_1.8_mapa_pro_1b.pt",
        sha256="7dae84f028ee",
        subdir="arkos-1.8",
        max_seats=2,
        description="Arkos 1.8 MapA-Pro 1B (2P Marine Draft plana M4 specialist, V_obs)",
    ),
}

_ALIASES = {
    "1.9": "1.9-universal",
    "u19": "1.9-universal",
    "universal": "1.9-universal",
    "arkos-1.9": "1.9-universal",
    "1.8": "1.8-omni-3b",
    "1.8-omni": "1.8-omni-3b",
    "omni": "1.8-omni-3b",
    "map0": "1.8-map0-3b",
    "map0-pro": "1.8-map0-pro-1b",
    "mapa-pro": "1.8-mapa-pro-1b",
}


def default_models_dir() -> Path:
    env = os.environ.get("ARKOS_MODELS_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return (REPO_ROOT / "models").resolve()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _verify_sha256(path: Path, expected: str) -> None:
    if not expected:
        return
    actual = sha256_file(path)
    if not actual.lower().startswith(expected.lower()):
        raise ValueError(
            f"SHA256 mismatch for {path.name}: expected prefix {expected}, got {actual}"
        )


def resolve_model_path(model_or_path: str, models_dir: Optional[Path] = None) -> tuple[Path, Optional[ModelSpec]]:
    """Resolve either an explicit .pt file path or a registry alias (e.g. '1.9-universal')."""
    p = Path(model_or_path).expanduser()
    if p.is_file():
        return p.resolve(), None
    key = _ALIASES.get(model_or_path.strip().lower(), model_or_path.strip().lower())
    if key not in MODEL_REGISTRY:
        known = ", ".join(sorted(MODEL_REGISTRY.keys()))
        raise FileNotFoundError(
            f"Model '{model_or_path}' not found as a file and not a known alias ({known})."
        )
    spec = MODEL_REGISTRY[key]
    base = (models_dir or default_models_dir()).resolve()
    target = base / spec.subdir / spec.filename
    return target, spec


def ensure_model(
    model_or_path: str,
    *,
    models_dir: Optional[Path] = None,
    auto_download: bool = True,
    verify_hash: bool = True,
) -> Path:
    """Return a local verified checkpoint path, downloading from GitHub Releases if needed."""
    target, spec = resolve_model_path(model_or_path, models_dir=models_dir)
    if target.is_file():
        if verify_hash and spec is not None:
            _verify_sha256(target, spec.sha256)
        return target
    if spec is None or not auto_download:
        raise FileNotFoundError(f"Checkpoint not found: {target}")

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".download")
    url = spec.download_url
    sys.stderr.write(f"[arkos] Downloading {spec.alias} from {url} -> {target}\n")
    sys.stderr.flush()
    req = urllib.request.Request(url, headers={"User-Agent": "arkos-bot-api/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            last_pct = -1
            while True:
                buf = resp.read(1 << 19)
                if not buf:
                    break
                out.write(buf)
                done += len(buf)
                if total > 0:
                    pct = int(done * 100 // total)
                    if pct >= last_pct + 10 or pct == 100:
                        last_pct = pct
                        sys.stderr.write(
                            f"\r[arkos] {spec.filename}: {done / (1 << 20):.1f}/{total / (1 << 20):.1f} MB ({pct}%)"
                        )
                        sys.stderr.flush()
        sys.stderr.write("\n")
        if verify_hash:
            _verify_sha256(tmp, spec.sha256)
        tmp.replace(target)
        return target
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Download and verify Arkos 1.8 / 1.9 checkpoints from GitHub Releases.")
    ap.add_argument("models", nargs="*", default=["1.9-universal"], help="Model aliases to download")
    ap.add_argument("--models-dir", default=None, help="Target models directory (default: ./models)")
    ap.add_argument("--list", action="store_true", help="List available models")
    args = ap.parse_args()
    if args.list:
        for k, sp in MODEL_REGISTRY.items():
            print(f"{k:18s}  {sp.description}\n{'':20s}{sp.download_url}")
    else:
        mdir = Path(args.models_dir) if args.models_dir else None
        for m in args.models:
            path = ensure_model(m, models_dir=mdir, auto_download=True, verify_hash=True)
            print(f"[OK] {m} -> {path}")
