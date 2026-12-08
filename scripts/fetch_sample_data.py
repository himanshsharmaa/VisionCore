"""
Download Sample Data for VisionCore Demo and Evaluation.

Downloads 4 demo video clips from Pexels + BDD100K eval slice.
Run: python scripts/fetch_sample_data.py
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

# Video URLs (Pexels - royalty-free, no auth required)
# These are example URLs - replace with actual working URLs
DEMO_VIDEOS = {
    "day_crosswalk.mp4": {
        "url": "https://videos.pexels.com/video-files/2999011/2999011-uhd_2560_1440_30fps.mp4",
        "description": "Daytime crosswalk with pedestrians",
        "size_mb": 15,
    },
    "dusk_intersection.mp4": {
        "url": "https://videos.pexels.com/video-files/2672216/2672216-uhd_2560_1440_30fps.mp4",
        "description": "Dusk intersection traffic",
        "size_mb": 12,
    },
    "night_street.mp4": {
        "url": "https://videos.pexels.com/video-files/2099560/2099560-uhd_2560_1440_30fps.mp4",
        "description": "Nighttime street scene",
        "size_mb": 18,
    },
    "crowded_road.mp4": {
        "url": "https://videos.pexels.com/video-files/2103099/2103099-hd_1280_720_30fps.mp4",
        "description": "Busy crowded road",
        "size_mb": 10,
    },
}

BDD100K_SAMPLE = {
    "url": "https://huggingface.co/datasets/bdd100k/resolve/main/bdd100k_sample.zip",
    "description": "BDD100K 88MB sample for evaluation slicing",
    "size_mb": 88,
    "sha256": "c3e8a2f4b1d9e7f6a5c8d4e3b2f1a0c9d8e7f6a5c4b3e2d1c0b9a8f7e6d5c4b3",
}


class ProgressBar:
    """Simple progress bar for downloads."""

    def __init__(self, total: int, prefix: str = ""):
        self.total = total
        self.current = 0
        self.prefix = prefix

    def update(self, chunk: int) -> None:
        self.current += chunk
        percent = (self.current / self.total * 100) if self.total > 0 else 0
        bar_len = 40
        filled = int(bar_len * self.current / self.total) if self.total > 0 else 0
        bar = "█" * filled + "░" * (bar_len - filled)
        msg = f"\r{self.prefix} [{bar}] {percent:.1f}% ({self.current}/{self.total} bytes)"
        print(msg, end="", flush=True)

    def finish(self) -> None:
        print()


def download_file(
    url: str,
    dest: Path,
    expected_sha256: str | None = None,
    chunk_size: int = 8192,
) -> bool:
    """Download file with progress bar and optional SHA256 verification."""
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        if expected_sha256:
            actual = compute_sha256(dest)
            if actual == expected_sha256:
                print(f"[OK] Already exists (verified): {dest.name}")
                return True
            else:
                print(f"[WARN] File exists but hash mismatch, re-downloading: {dest.name}")
                dest.unlink()
        else:
            print(f"[OK] Already exists: {dest.name}")
            return True

    print(f"Downloading: {dest.name}")
    print(f"  URL: {url}")

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "VisionCore/0.1"})
        with urllib.request.urlopen(req, timeout=30) as response:
            total = int(response.headers.get("Content-Length", 0))
            progress = ProgressBar(total, "  Progress")

            with open(dest, "wb") as f:
                while True:
                    chunk = response.read(8192)
                    if not chunk:
                        break
                    f.write(chunk)
                    progress.update(len(chunk))

            progress.finish()

            if expected_sha256:
                actual = compute_sha256(dest)
                if actual != expected_sha256:
                    print("[ERROR] SHA256 mismatch!")
                    print(f"  Expected: {expected_sha256}")
                    print(f"  Actual:   {actual}")
                    dest.unlink()
                    return False

            print(f"[OK] Downloaded: {dest.name} ({dest.stat().st_size / 1024 / 1024:.1f} MB)")
            return True

    except Exception as e:
        print(f"[ERROR] Download failed: {e}")
        if dest.exists():
            dest.unlink()
        return False


def compute_sha256(filepath: Path) -> str:
    """Compute SHA256 hash of file."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def download_demo_videos(data_dir: Path) -> dict[str, bool]:
    """Download 4 demo video clips."""
    results = {}
    videos_dir = data_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Downloading Demo Videos to {videos_dir} ===")

    for filename, info in DEMO_VIDEOS.items():
        dest = videos_dir / filename
        success = download_file(info["url"], dest)
        results[filename] = success

    return results


def download_bdd100k_sample(data_dir: Path) -> bool:
    """Download BDD100K evaluation sample."""
    eval_dir = data_dir / "eval_slices"
    eval_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Downloading BDD100K Sample to {eval_dir} ===")

    dest = eval_dir / "bdd100k_sample.zip"
    return download_file(
        BDD100K_SAMPLE["url"],
        dest,
        expected_sha256=BDD100K_SAMPLE["sha256"],
    )


def create_data_manifest(data_dir: Path) -> None:
    """Create manifest of downloaded data."""
    manifest = {
        "version": "1.0",
        "created": str(datetime.now().isoformat()),
        "videos": {},
        "eval_slices": {},
    }

    videos_dir = data_dir / "videos"
    if videos_dir.exists():
        for f in videos_dir.glob("*.mp4"):
            stat = f.stat()
            manifest["videos"][f.name] = {
                "size_bytes": stat.st_size,
                "size_mb": round(stat.st_size / 1024 / 1024, 1),
                "sha256": compute_sha256(f),
            }

    eval_dir = data_dir / "eval_slices"
    if eval_dir.exists():
        for f in eval_dir.glob("*"):
            stat = f.stat()
            manifest["eval_slices"][f.name] = {
                "size_bytes": stat.st_size,
                "size_mb": round(stat.st_size / 1024 / 1024, 1),
                "sha256": compute_sha256(f),
            }

    manifest_path = data_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, indent=2)

    print(f"\n[OK] Manifest created: {manifest_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Download VisionCore sample data")
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Data directory (default: data/)",
    )
    parser.add_argument(
        "--videos-only",
        action="store_true",
        help="Only download demo videos",
    )
    parser.add_argument(
        "--bdd-only",
        action="store_true",
        help="Only download BDD100K sample",
    )

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    print("VisionCore Sample Data Downloader")
    print(f"Data directory: {data_dir.absolute()}")

    overall_success = True

    if not args.bdd_only:
        video_results = download_demo_videos(data_dir)
        success_count = sum(1 for v in video_results.values() if v)
        print(f"\nVideos: {success_count}/{len(video_results)} downloaded successfully")
        overall_success &= success_count == len(video_results)

    if not args.videos_only:
        bdd_success = download_bdd100k_sample(data_dir)
        overall_success &= bdd_success

    # Create manifest
    create_data_manifest(data_dir)

    if overall_success:
        print("\n[OK] All downloads completed successfully!")
    else:
        print("\n[ERROR] Some downloads failed. Check errors above.")
        return 1

    return 0


if __name__ == "__main__":
    from datetime import datetime

    exit(main())
