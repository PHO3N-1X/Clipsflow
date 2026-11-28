"""Run with Python 3.11 or 3.12: python main.py."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


def main() -> int:
    if sys.version_info[:2] not in {(3, 11), (3, 12)}:
        print("ClipsFlow requires Python 3.11 or 3.12. Run with python3.11 main.py or py -3.11 main.py.", file=sys.stderr)
        return 1
    required = {"flet": "Flet", "flet_desktop": "Flet desktop client"}
    missing = [label for module, label in required.items() if importlib.util.find_spec(module) is None]
    if missing:
        print(f"Missing: {', '.join(missing)}. Install requirements-ui.txt using the README instructions.", file=sys.stderr)
        return 1
    import flet as ft
    from desktop import prepare_desktop
    from media import FFmpegRuntime
    from ui import ClipsFlowUI

    try:
        prepare_desktop(Path(__file__).resolve().parent / ".runtime")
    except (OSError, RuntimeError) as exc:
        print(f"ClipsFlow could not prepare its desktop client: {exc}", file=sys.stderr)
        return 1

    runtime = FFmpegRuntime()
    sessions = []
    async def launch(page: ft.Page) -> None:
        app = ClipsFlowUI(page, runtime)
        sessions.append(app)
        await app.start()
    try:
        ft.app(target=launch, view=ft.AppView.FLET_APP,
               assets_dir=str(Path(__file__).resolve().parent / "assets"))
    finally:
        for app in sessions:
            app.close_workers()
        runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
