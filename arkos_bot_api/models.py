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
    engine_family: str
    description: str

    @property
    def download_url(self) -> str:
        return f"https://github.com/{GITHUB_REPO}/releases/download/{self.release_tag}/{self.filename}"


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "2.2-1.80b": ModelSpec(
        alias="2.2-1.80b",
        release_tag="arkos-2.2",
        filename="arkos_2.2_1.80b_vobs_v2.pt",
        sha256="e13ab2e4856243fa6f89d0ff1e7922370d3ed1cb2fb8d4a7f16e3e3a47de805e",
        subdir="arkos-2.2",
        max_seats=2,
        engine_family="v22",
        description="Arkos 2.2 (1.80B FastArkNovaV21FPNet, enc_v21, 2P Marine Draft all 25 maps, zero-leak V_obs v2 + MacroSearch v10)",
    ),
    "2.2-universal": ModelSpec(
        alias="2.2-universal",
        release_tag="arkos-2.2",
        filename="arkos_2.2_universal_600m_vobs_v2.pt",
        sha256="893b8c8617faba773ff6e42b24013c35d92f643c2e6276fa48f0d35f9a82e60e",
        subdir="arkos-2.2",
        max_seats=4,
        engine_family="v22u",
        description="Arkos 2.2 Universal 600M (FastArkNovaV21UFPNet, enc_v21u, 2P/3P/4P x Base/Marine x Draft/NoDraft/Peaceful x all 25 maps, zero-leak V_obs v2 ECE=1.12% + MacroSearch v10/v10-MP)",
    ),
    "2.0-4.5b": ModelSpec(
        alias="2.0-4.5b",
        release_tag="arkos-2.0",
        filename="arkos_2.0_4.5b_multihead.pt",
        sha256="27e47a526ba0c43d402d8f3cdb8afb1d2da08acceb840ca528df1a8e651a243a",
        subdir="arkos-2.0",
        max_seats=2,
        engine_family="v20",
        description="Arkos 2.0 v4 (M5-v4-20M, 4.5B + CRN-RGSC, 2P Marine Draft all 25 maps, V_obs ECE=1.43% + Learned BeliefNet V1 T=0.80)",
    ),
    "2.0-4.5b-vobs": ModelSpec(
        alias="2.0-4.5b-vobs",
        release_tag="arkos-2.0",
        filename="arkos_2.0_4.5b_vobs.pt",
        sha256="0951e10f8be82d45fa3f290c592a7d702350ff4060a55c328946d7115bcac3f",
        subdir="arkos-2.0",
        max_seats=2,
        engine_family="v20",
        description="Arkos 2.0 v4 (M5-v4-20M, 4.5B + CRN-RGSC, slim V_obs-only checkpoint without BeliefNet)",
    ),
    "1.9-universal": ModelSpec(
        alias="1.9-universal",
        release_tag="arkos-1.9-universal",
        filename="arkos_1.9_universal_600m.pt",
        sha256="a3c7a73d45f8e1f2ef9c9b4f9cc2087ad75c2fd8d698dceaf90980be9ee39baa",
        subdir="arkos-1.9",
        max_seats=4,
        engine_family="v19",
        description="Arkos 1.9 Universal 600M (legacy 2P/3P/4P x Base/Marine x all 25 maps, V_obs zero-leak)",
    ),
}

_ALIASES = {
    "2.2": "2.2-1.80b",
    "1.80b": "2.2-1.80b",
    "180b": "2.2-1.80b",
    "arkos-2.2": "2.2-1.80b",
    "flagship": "2.2-1.80b",
    "u22": "2.2-universal",
    "2.2u": "2.2-universal",
    "2.2-u": "2.2-universal",
    "2.2-600m": "2.2-universal",
    "arkos-2.2-universal": "2.2-universal",
    "universal": "2.2-universal",
    "2.0": "2.0-4.5b",
    "4.5b": "2.0-4.5b",
    "arkos-2.0": "2.0-4.5b",
    "2.0-multihead": "2.0-4.5b",
    "2.0-vobs": "2.0-4.5b-vobs",
    "4.5b-vobs": "2.0-4.5b-vobs",
    "1.9": "1.9-universal",
    "u19": "1.9-universal",
    "arkos-1.9": "1.9-universal",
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

    ap = argparse.ArgumentParser(description="Download and verify Arkos checkpoints from GitHub Releases.")
    ap.add_argument("models", nargs="*", default=["2.2", "2.2-universal"], help="Model aliases to download")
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
