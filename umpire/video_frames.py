"""Check video frame ordinals independently of container and audio duration."""
from functools import lru_cache
from pathlib import Path
import subprocess

import imageio_ffmpeg


@lru_cache(maxsize=128)
def _count(path, modified, size, decode):
    # Stream copy is a quick discrepancy check only. One compressed packet
    # need not contain exactly one displayed frame. Only a successful strict
    # decode with no frame-rate conversion can replace the header count.
    mode = ["-fps_mode", "passthrough"] if decode else ["-c:v", "copy"]
    try:
        result = subprocess.run([
            imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-nostats",
            "-progress", "pipe:1", "-xerror", "-err_detect", "explode",
            "-i", str(path), "-map", "0:v:0", *mode, "-f", "null", "-",
        ], capture_output=True, timeout=120 if decode else 15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, RuntimeError, subprocess.SubprocessError):
        return None
    if result.returncode or result.stderr.strip():
        return None
    progress = dict(line.split(b"=", 1) for line in result.stdout.splitlines() if b"=" in line)
    value = progress.get(b"frame", b"").strip()
    if progress.get(b"progress") != b"end" or not value.isdigit():
        return None
    return int(value) or None


def source_frame_count(path: Path, reported: int | None = None) -> int | None:
    """Supply the reported count for fast preflight. Omit it to verify a failed read."""
    path = Path(path).resolve()
    stat = path.stat()
    key = (path, stat.st_mtime_ns, stat.st_size)
    if reported and _count(*key, False) == reported:
        return reported
    return _count(*key, True)


def clip_end_seconds(meta, end_s):
    """Accept an old tab's selection in a verified metadata-only tail."""
    seconds = meta["frames"] / meta["fps"]
    advertised = meta.get("reported_frames", meta["frames"]) / meta["fps"]
    if end_s > max(seconds, advertised):
        raise ValueError(f"Clip end must be within the video ({seconds:.2f} s)")
    return min(end_s, seconds)


def advance_source_frames(cap, start, end, stop=None):
    """Skip by decoded ordinal. Timestamp seeking can land a frame late."""
    for index in range(start, end):
        if stop is not None and stop():
            return False
        if not cap.grab():
            raise ValueError(f"Video decoding ended early at frame {index}")
    return True
