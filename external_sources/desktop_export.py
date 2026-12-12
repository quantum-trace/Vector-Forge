"""Safe Desktop export for local VectorForge deployments."""

import hashlib
import os
import re
import subprocess

from pathlib import Path


def get_desktop_directory():
    configured = os.environ.get("VF_DESKTOP_DIR")

    if configured:
        desktop = Path(configured).expanduser()

    else:
        try:
            windows_path = subprocess.check_output(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-Command",
                    '[Environment]::GetFolderPath("Desktop")',
                ],
                text=True,
                timeout=10,
            ).strip()

            if not windows_path:
                raise RuntimeError("Windows Desktop path is empty.")

            linux_path = subprocess.check_output(
                ["wslpath", "-u", windows_path],
                text=True,
                timeout=5,
            ).strip()

            desktop = Path(linux_path)

        except (OSError, subprocess.SubprocessError):
            desktop = Path.home() / "Desktop"

    if not desktop.is_dir():
        raise FileNotFoundError(
            f"Desktop directory not found: {desktop}"
        )

    if not os.access(desktop, os.W_OK):
        raise PermissionError(
            f"Desktop directory is not writable: {desktop}"
        )

    return desktop


def save_image_to_desktop(image_bytes, filename):
    if not isinstance(image_bytes, bytes) or not image_bytes:
        raise ValueError("Invalid image bytes.")

    desktop = get_desktop_directory()

    filename = re.sub(
        r'[<>:"/\\|?*\x00-\x1f]',
        "_",
        str(filename),
    ).strip(" .")

    if not filename:
        raise ValueError("Invalid filename.")

    suffix = Path(filename).suffix.lower()

    if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise ValueError("Unsupported image extension.")

    stem = Path(filename).stem[:100]

    reserved = {
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }

    if stem.split(".")[0].upper() in reserved:
        stem = "_" + stem

    digest = hashlib.sha256(image_bytes).hexdigest()

    for index in range(1000):
        name = (
            f"{stem}{suffix}"
            if index == 0
            else f"{stem}_{index}{suffix}"
        )

        target = desktop / name

        try:
            stream = target.open("xb")
        except FileExistsError:
            if (
                target.is_file()
                and target.stat().st_size == len(image_bytes)
                and hashlib.sha256(
                    target.read_bytes()
                ).hexdigest() == digest
            ):
                return target

            continue

        try:
            with stream:
                stream.write(image_bytes)
                stream.flush()
                os.fsync(stream.fileno())

        except Exception:
            target.unlink(missing_ok=True)
            raise

        return target

    raise RuntimeError("Unable to allocate a unique filename.")
