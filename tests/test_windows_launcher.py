"""The movable Windows launcher (packaging/windows/launcher.cs): starts app\\Searchingtih.exe next to
itself, remembers that folder, and still starts it after being copied elsewhere."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows launcher")

ROOT = Path(__file__).resolve().parents[1]
CSC = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Microsoft.NET" / "Framework64" / "v4.0.30319" / "csc.exe"
FAKE_APP = """
class FakeApp {
    static void Main(string[] args) {
        System.IO.File.WriteAllText(System.Environment.GetEnvironmentVariable("SEARCHINGTIH_TEST_MARKER"),
            System.Environment.CurrentDirectory + "\\n" + string.Join("|", args));
    }
}
"""


def _compile(source: Path, out: Path, *extra: str) -> None:
    subprocess.run([str(CSC), "/nologo", "/target:winexe", "/codepage:65001", *extra, f"/out:{out}", str(source)],
                   check=True, capture_output=True)


KEY = r"Software\Searchingtih"


def _read_install_dir() -> str | None:
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, KEY) as key:
            return winreg.QueryValueEx(key, "InstallDir")[0]
    except OSError:
        return None


@pytest.fixture
def remembered():
    """Keep the user's real InstallDir value and put it back afterwards (or remove the key again)."""
    import winreg
    try:
        winreg.OpenKey(winreg.HKEY_CURRENT_USER, KEY).Close()
        key_existed = True
    except OSError:
        key_existed = False
    saved = _read_install_dir()
    yield _read_install_dir
    if not key_existed:
        try:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, KEY)
        except OSError:
            pass
        return
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, KEY, 0, winreg.KEY_SET_VALUE) as key:
        if saved is None:
            try:
                winreg.DeleteValue(key, "InstallDir")
            except OSError:
                pass
        else:
            winreg.SetValueEx(key, "InstallDir", 0, winreg.REG_SZ, saved)


def _run(launcher: Path, marker: Path, *args: str) -> str:
    marker.unlink(missing_ok=True)
    env = {**os.environ, "SEARCHINGTIH_TEST_MARKER": str(marker)}
    assert subprocess.run([str(launcher), *args], env=env, timeout=60).returncode == 0
    deadline = time.time() + 30
    while time.time() < deadline:
        if marker.exists() and marker.stat().st_size:     # written completely by the fake app
            break
        time.sleep(0.1)
    time.sleep(0.2)
    return marker.read_text(encoding="utf-8")


@pytest.mark.skipif(not CSC.exists(), reason="no .NET Framework C# compiler")
def test_launcher_starts_the_app_next_to_it_and_after_being_moved(tmp_path: Path, remembered) -> None:
    installed = tmp_path / "Searchingtih folder"
    app = installed / "app"
    (app / "_internal").mkdir(parents=True)
    fake = tmp_path / "fake.cs"
    fake.write_text(FAKE_APP, encoding="utf-8")
    _compile(fake, app / "Searchingtih.exe")
    _compile(ROOT / "packaging" / "windows" / "launcher.cs", installed / "Searchingtih.exe",
             "/reference:System.Windows.Forms.dll")
    marker = tmp_path / "marker.txt"

    cwd, args = _run(installed / "Searchingtih.exe", marker, "a b", 'q"x', "c:\\dir\\", "").split("\n")
    assert Path(cwd) == app                                    # started in its own folder
    assert args.split("|") == ["a b", 'q"x', "c:\\dir\\", ""]  # arguments arrive unchanged
    assert Path(remembered()) == installed

    moved = tmp_path / "elsewhere" / "Searchingtih.exe"
    moved.parent.mkdir()
    (installed / "Searchingtih.exe").replace(moved)            # the launcher alone, moved away
    cwd, _ = _run(moved, marker).split("\n")
    assert Path(cwd) == app
    assert Path(remembered()) == installed                     # a moved launcher does not overwrite it
