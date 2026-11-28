"""Prepare the installed native client without downloads or a global cache."""
from __future__ import annotations

import importlib.metadata
import os
from pathlib import Path
import sys
import tarfile
import tempfile


def prepare_desktop(cache_directory: Path) -> Path:
    import flet_desktop

    assets = Path(flet_desktop.__file__).resolve().parent / "app"
    version = importlib.metadata.version("flet-desktop")
    if sys.platform == "darwin":
        root = cache_directory / f"flet-{version}"
        client = root / "Flet.app" / "Contents" / "MacOS" / "Flet"
        if not client.is_file():
            archive = assets / "flet-macos.tar.gz"
            if not archive.is_file():
                raise RuntimeError("The installed Flet wheel is missing its Mac desktop client. Reinstall requirements-ui.txt.")
            cache_directory.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="flet-", dir=cache_directory) as temporary:
                staging = Path(temporary)
                # Flet's own extraction helper validates archive paths and
                # supports all supported Python 3.11/3.12 patch releases.
                from flet.utils import safe_tar_extractall
                with tarfile.open(archive, "r:gz") as source:
                    safe_tar_extractall(source, str(staging))
                bundle = staging / "Flet.app"
                if not (bundle / "Contents" / "MacOS" / "Flet").is_file():
                    raise RuntimeError("The Flet desktop archive is incomplete.")
                root.mkdir(parents=True, exist_ok=True)
                bundle.rename(root / "Flet.app")
        os.environ["FLET_VIEW_PATH"] = str(root.resolve())
        return client
    if sys.platform == "win32":
        client = assets / "flet" / "flet.exe"
        if not client.is_file():
            raise RuntimeError("The installed Flet wheel is missing its Windows desktop client. Reinstall requirements-ui.txt.")
        return client
    raise RuntimeError("This ClipsFlow desktop package targets macOS and Windows.")
