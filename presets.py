"""Local visual presets. Only a complete, validated document replaces the last save."""
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import tempfile

DEFAULT = dict(font_size=28, text_color="#FFFF00", highlight_spoken_word=True,
               highlight_color="#C5D86D", outline_padding=2, black_bg_box=False,
               casing="original", strip_trailing_punct=False, reels_mode=False,
               words_per_line=3, canvas_format="vertical", pos_x=.5, pos_y=.82)
BUILTINS = {
    "Reels Yellow": dict(DEFAULT, highlight_color="#FFFF00", reels_mode=True, strip_trailing_punct=True),
    "Clean White": dict(DEFAULT, text_color="#FFFFFF", font_size=24),
    "Dark Box": dict(DEFAULT, text_color="#FFFFFF", font_size=24, black_bg_box=True),
}
CHOICES = dict(font_size=range(12,73), outline_padding=range(4), words_per_line=(2,3,4),
               text_color=("#FFFF00","#FFFFFF","#00FFFF"), highlight_color=("#FFFF00","#C5D86D"),
               casing=("original","upper","lower","title"), canvas_format=("original","vertical","square"))


def validated(values):
    if not isinstance(values, dict):
        raise ValueError("Invalid kit.")
    result = dict(DEFAULT)
    for key, default in DEFAULT.items():
        value = values.get(key, default)
        if key in ("pos_x","pos_y"):
            if type(value) not in (int,float) or not math.isfinite(value):
                raise ValueError("Invalid position.")
            value = max(.08,min(.92,value))
        elif type(value) is not type(default) or (key in CHOICES and value not in CHOICES[key]):
            raise ValueError(f"Invalid {key}.")
        result[key] = value
    return result


@contextmanager
def _store_lock(path):
    # Lock a stable sibling, because os.replace changes the JSON file's inode.
    with path.with_suffix(path.suffix + ".lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX)
        yield  # Closing the handle releases the OS lock, including on process exit.


class Presets:
    def __init__(self, path: Path):
        self.path = path
        self.kits, self.active, self.notice = {}, None, ""
        try:
            if not path.exists():
                with _store_lock(path):
                    if not path.exists():
                        self._write({}, None)
            self.kits, self.active, self.notice = self._read()
        except OSError as exc:
            self.notice = f"Could not open brand kits: {exc}"

    def _read(self):
        kits, notice = {}, ""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            for name, kit in data["kits"].items():
                if name.strip() and name.casefold() not in {n.casefold() for n in BUILTINS}:
                    try:
                        kits[name] = validated(kit)
                    except (ValueError, OverflowError):
                        notice = "Skipped an invalid brand kit. Other kits are available."
            active = data.get("active_preset")
            return kits, active if active in kits or active in BUILTINS else None, notice
        except FileNotFoundError:
            return {}, None, ""
        except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
            return kits, None, "Could not read all brand kits. Available styles can still be used."

    def _write(self, kits, active):
        with tempfile.TemporaryDirectory(dir=self.path.parent) as folder:
            staged = Path(folder) / self.path.name
            staged.write_text(json.dumps(dict(kits=kits, active_preset=active), ensure_ascii=False, indent=2),
                              encoding="utf-8")
            os.replace(staged, self.path)

    def commit(self, kits, active, *, save_name=None):
        """Merge the caller's changes into the current store under an interprocess lock."""
        removed = self.kits.keys() - kits.keys()
        updates = {name: validated(kit) for name, kit in kits.items()
                   if name == save_name or kit != self.kits.get(name)}
        with _store_lock(self.path):
            latest, disk_active, notice = self._read()
            names = {name.casefold(): name for name in latest}
            for name in removed:
                latest.pop(names.get(name.casefold(), name), None)
            for name, kit in updates.items():
                canonical = names.get(name.casefold(), name)
                latest[canonical] = kit
                if active == name:
                    active = canonical
            if active is not None and active not in latest and active not in BUILTINS:
                self.kits, self.active, self.notice = latest, disk_active, notice
                raise ValueError("This kit was removed in another window. Choose another kit.")
            self._write(latest, active)
            self.kits, self.active, self.notice = latest, active, ""
