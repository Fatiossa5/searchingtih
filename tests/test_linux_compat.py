"""Linux / POSIX compatibility: FIFOs, case-sensitive file systems, symlinks, line endings,
``packaging/linux/install.sh`` and QSettings in IniFormat (the Linux backend).

POSIX-only tests are skipped on Windows; they run in CI on ubuntu (Python 3.10 and 3.13).
Everything else runs on every platform.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from searchingtih.core import LoadOptions, Severity, load_dataset
from searchingtih.core import loader
from searchingtih.core.class_names import INFERRED_SOURCE
from searchingtih.core.textio import read_bytes
from tests.fixtures.synthetic import DatasetSpec, build_dataset, write_raw

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

POSIX_ONLY = pytest.mark.skipif(os.name == "nt", reason="POSIX-only behaviour (runs on Linux CI)")
HAS_MKFIFO = pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="os.mkfifo not available")

LINE = "0 0.5 0.5 0.2 0.2"
REPO = Path(__file__).resolve().parents[1]
INSTALL_SH = REPO / "packaging" / "linux" / "install.sh"


def _codes(ds) -> list[str]:
    return [issue.code for issue in ds.issues]


def _issues_for(ds, code: str) -> list:
    return [issue for issue in ds.issues if issue.code == code]


# --------------------------------------------------------------------------------------------
# 1. FIFO named like a label file must not block loading
# --------------------------------------------------------------------------------------------

def _release_fifo(path: Path) -> None:
    """Open the FIFO for writing (non-blocking) and close it, so a reader stuck in open() gets EOF."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
    except OSError:   # no reader is waiting (ENXIO) — nothing to release
        return
    os.close(fd)


def _run_guarded(target: Callable[[], object], fifos: list[Path], timeout: float = 10.0) -> object:
    """Run ``target`` in a daemon thread; fail (after releasing the FIFOs) if it does not finish in time."""
    outcome: dict[str, object] = {}

    def body() -> None:
        try:
            outcome["value"] = target()
        except BaseException as exc:   # noqa: BLE001 - re-raised in the test thread
            outcome["error"] = exc

    thread = threading.Thread(target=body, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        for fifo in fifos:
            _release_fifo(fifo)
        thread.join(5)
        pytest.fail(f"blocked on a FIFO for more than {timeout:.0f} s")
    if "error" in outcome:
        raise outcome["error"]  # type: ignore[misc]
    return outcome.get("value")


@POSIX_ONLY
@HAS_MKFIFO
def test_read_bytes_rejects_fifo_without_blocking(tmp_path: Path) -> None:
    """textio.read_bytes on a FIFO raises OSError at once instead of waiting for a writer."""
    fifo = tmp_path / "x.txt"
    os.mkfifo(fifo)

    def attempt() -> str:
        try:
            read_bytes(fifo, 1000)
        except OSError as exc:
            return str(exc)
        return "no error"

    message = _run_guarded(attempt, [fifo])
    assert message != "no error"
    assert "not a regular file" in str(message)


@POSIX_ONLY
@HAS_MKFIFO
@pytest.mark.parametrize("workers", [1, 8])
def test_fifo_label_file_gives_read_error(tmp_path: Path, workers: int) -> None:
    """A FIFO named train/labels/x.txt yields a read_error issue; the regular label is still loaded."""
    root = build_dataset(tmp_path / "ds", DatasetSpec(["a"], {"train": {"a": [LINE]}}))
    fifo = root / "train" / "labels" / "x.txt"
    os.mkfifo(fifo)
    ds = _run_guarded(lambda: load_dataset(root, LoadOptions(read_workers=workers)), [fifo])
    assert list(ds.files["file"]) == ["train/labels/a.txt"]
    errors = _issues_for(ds, "read_error")
    assert [(i.split, i.file, i.severity) for i in errors] == [("train", "train/labels/x.txt", Severity.ERROR)]


@POSIX_ONLY
@HAS_MKFIFO
def test_fifo_metadata_and_image_names_do_not_block(tmp_path: Path) -> None:
    """FIFOs named classes.txt, data.yaml and <stem>.jpg are never opened: classes are inferred, the
    image FIFO only counts as a name (image_without_label)."""
    root = build_dataset(tmp_path / "ds", DatasetSpec(["a"], {"train": {"a": [LINE]}}, class_source="none"))
    fifos = [root / "classes.txt", root / "data.yaml", root / "train" / "images" / "y.jpg"]
    for fifo in fifos:
        os.mkfifo(fifo)
    ds = _run_guarded(lambda: load_dataset(root), fifos)
    assert ds.classes.source == INFERRED_SOURCE
    assert ds.classes.names == ["class_0"]
    assert [i.params["image"] for i in _issues_for(ds, "image_without_label")] == ["y"]


@POSIX_ONLY
@HAS_MKFIFO
def test_fifo_coco_annotation_gives_read_error(tmp_path: Path) -> None:
    """A FIFO named like a COCO export (_annotations.coco.json) is reported, not read."""
    root = tmp_path / "ds"
    (root / "train").mkdir(parents=True)
    fifo = root / "train" / "_annotations.coco.json"
    os.mkfifo(fifo)
    ds = _run_guarded(lambda: load_dataset(root), [fifo])
    assert [i.file for i in _issues_for(ds, "read_error")] == ["train/_annotations.coco.json"]
    assert ds.files.empty


# --------------------------------------------------------------------------------------------
# 2. Case-sensitive file systems
# --------------------------------------------------------------------------------------------

def test_mixed_case_folders_files_and_extensions_are_found(tmp_path: Path) -> None:
    """Train/Labels, VALID/labels, Classes.TXT, .TXT labels and .JPG images are all recognized and
    label/image names match (no orphans)."""
    root = tmp_path / "ds"
    write_raw(root, "Classes.TXT", "cat\ndog\n")
    write_raw(root, "Train/Labels/a.TXT", LINE + "\n")
    write_raw(root, "Train/Images/a.JPG", b"")
    write_raw(root, "VALID/labels/b.txt", "1 0.5 0.5 0.1 0.1\n")
    write_raw(root, "VALID/images/b.Jpeg", b"")
    write_raw(root, "Train/Labels/Classes.TXT", "not a label\n")   # metadata next to labels is skipped
    ds = load_dataset(root)
    assert list(ds.splits) == ["train", "valid"]
    assert sorted(ds.files["file"]) == ["Train/Labels/a.TXT", "VALID/labels/b.txt"]
    assert ds.classes.names == ["cat", "dog"] and ds.classes.source == "Classes.TXT"
    assert ds.splits["train"].dir_name == "Train"
    assert not {"image_without_label", "label_without_image", "wrong_value_count"} & set(_codes(ds))


def test_mixed_case_type_first_layout_and_yaml(tmp_path: Path) -> None:
    """Ultralytics layout with Labels/TRAIN + Images/TRAIN and a Data.YAML class file."""
    root = tmp_path / "ds"
    write_raw(root, "Data.YAML", "names: [kedi]\n")
    write_raw(root, "Labels/TRAIN/a.txt", LINE + "\n")
    write_raw(root, "Images/TRAIN/a.PNG", b"")
    ds = load_dataset(root)
    assert list(ds.splits) == ["train"]
    assert list(ds.files["file"]) == ["Labels/TRAIN/a.txt"]
    assert ds.classes.names == ["kedi"] and ds.classes.source == "Data.YAML"
    assert "image_without_label" not in _codes(ds) and "label_without_image" not in _codes(ds)


def test_normalize_key_is_case_sensitive_only_on_posix() -> None:
    """loader._normalize_key case-folds on Windows only."""
    expected = "dir/img_a" if os.name == "nt" else "Dir/IMG_a"
    assert loader._normalize_key("Dir/IMG_a") == expected


def test_label_image_matching_follows_platform_case_rules(tmp_path: Path) -> None:
    """a.txt vs A.jpg: matched on Windows (case-insensitive), two orphans on POSIX."""
    root = tmp_path / "ds"
    write_raw(root, "classes.txt", "a\n")
    write_raw(root, "train/labels/a.txt", LINE + "\n")
    write_raw(root, "train/images/A.jpg", b"")
    ds = load_dataset(root)
    orphans = ([i.params["image"] for i in _issues_for(ds, "image_without_label")],
               [i.file for i in _issues_for(ds, "label_without_image")])
    if os.name == "nt":
        assert orphans == ([], [])
    else:
        assert orphans == (["A"], ["train/labels/a.txt"])


def _case_sensitive(directory: Path) -> bool:
    """True if ``directory`` lives on a case-sensitive file system."""
    probe = directory / "case_probe"
    probe.touch()
    try:
        return not (directory / "CASE_PROBE").exists()
    finally:
        probe.unlink()


@POSIX_ONLY
def test_labels_differing_only_in_case_are_separate_files(tmp_path: Path) -> None:
    """On a case-sensitive FS, a.txt and A.txt are two labels, each matched to its own image."""
    if not _case_sensitive(tmp_path):
        pytest.skip("file system is case-insensitive")
    root = tmp_path / "ds"
    write_raw(root, "classes.txt", "a\n")
    for stem in ("a", "A"):
        write_raw(root, f"train/labels/{stem}.txt", LINE + "\n")
        write_raw(root, f"train/images/{stem}.jpg", b"")
    ds = load_dataset(root)
    assert sorted(ds.files["file"]) == ["train/labels/A.txt", "train/labels/a.txt"]
    assert len(ds.boxes) == 2
    assert "image_without_label" not in _codes(ds) and "label_without_image" not in _codes(ds)


def _make_case_twins(root: Path, kind: str) -> tuple[str, str]:
    """Create two folders differing only in case; return the label path each would contribute."""
    write_raw(root, "classes.txt", "a\n")
    if kind == "split":
        first, second = "train/labels/a.txt", "Train/labels/b.txt"
    else:
        first, second = "train/labels/a.txt", "train/Labels/b.txt"
    write_raw(root, first, LINE + "\n")
    write_raw(root, second, LINE + "\n")
    return first, second


@POSIX_ONLY
@pytest.mark.parametrize("kind", ["split", "labels_dir"])
def test_folders_differing_only_in_case_do_not_crash(tmp_path: Path, kind: str) -> None:
    """train + Train (or labels + Labels) in one folder: loading works and the all-lower-case
    folder is used, independent of the directory listing order."""
    if not _case_sensitive(tmp_path):
        pytest.skip("file system is case-insensitive")
    first, _second = _make_case_twins(tmp_path / "ds", kind)
    ds = load_dataset(tmp_path / "ds")
    assert list(ds.splits) == ["train"]
    assert list(ds.files["file"]) == [first]


@POSIX_ONLY
@pytest.mark.parametrize("kind", ["split", "labels_dir"])
def test_folders_differing_only_in_case_are_reported(tmp_path: Path, kind: str) -> None:
    """A train/Train (or labels/Labels) clash is reported instead of silently dropping one folder."""
    if not _case_sensitive(tmp_path):
        pytest.skip("file system is case-insensitive")
    _make_case_twins(tmp_path / "ds", kind)
    ds = load_dataset(tmp_path / "ds")
    found = [i for i in ds.issues if i.code == "case_duplicate_dir"]
    assert len(found) == 1
    assert {found[0].params["used"], found[0].params["ignored"]} in ({"train", "Train"}, {"labels", "Labels"})
    assert found[0].params["used"] == found[0].params["used"].lower()


# --------------------------------------------------------------------------------------------
# 3. File symlinks
# --------------------------------------------------------------------------------------------

def _symlink(link: Path, target: Path) -> None:
    """Create a file symlink; skip the test where that is not permitted (Windows without rights)."""
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"cannot create file symlink: {exc}")


def _base_dataset(tmp_path: Path) -> Path:
    return build_dataset(tmp_path / "ds", DatasetSpec(["a"], {"train": {"a": [LINE]}}, write_images=False))


def test_file_symlink_outside_root_is_not_read(tmp_path: Path) -> None:
    """labels/x.txt -> file outside the root: skipped with link_outside_root, its box is never loaded."""
    root = _base_dataset(tmp_path)
    secret = write_raw(tmp_path, "outside/secret.txt", "0 0.9 0.9 0.1 0.1\n")
    _symlink(root / "train" / "labels" / "x.txt", secret)
    ds = load_dataset(root)
    assert list(ds.files["file"]) == ["train/labels/a.txt"]
    assert len(ds.boxes) == 1
    assert [i.file for i in _issues_for(ds, "link_outside_root")] == ["train/labels/x.txt"]


def test_dangling_symlink_outside_root_is_reported(tmp_path: Path) -> None:
    """A dangling link pointing outside the root is reported like any outside link."""
    root = _base_dataset(tmp_path)
    _symlink(root / "train" / "labels" / "x.txt", tmp_path / "missing.txt")
    ds = load_dataset(root)
    assert list(ds.files["file"]) == ["train/labels/a.txt"]
    assert [i.file for i in _issues_for(ds, "link_outside_root")] == ["train/labels/x.txt"]


def test_file_symlink_inside_root_is_read(tmp_path: Path) -> None:
    """labels/y.txt -> another file inside the root is read normally (box from the target)."""
    root = _base_dataset(tmp_path)
    target = write_raw(root, "shared/y_source.txt", "0 0.25 0.75 0.1 0.2\n")
    _symlink(root / "train" / "labels" / "y.txt", target)
    ds = load_dataset(root)
    assert sorted(ds.files["file"]) == ["train/labels/a.txt", "train/labels/y.txt"]
    row = ds.boxes.loc[ds.boxes["file"] == "train/labels/y.txt"].iloc[0]
    assert (row["x_center"], row["y_center"], row["width"], row["height"]) == (0.25, 0.75, 0.1, 0.2)
    assert "link_outside_root" not in _codes(ds)


@POSIX_ONLY
def test_dangling_symlink_inside_root_gives_read_error(tmp_path: Path) -> None:
    """A dangling link whose target would be inside the root is listed but fails as read_error."""
    root = _base_dataset(tmp_path)
    _symlink(root / "train" / "labels" / "y.txt", root / "gone.txt")
    ds = load_dataset(root)
    assert list(ds.files["file"]) == ["train/labels/a.txt"]
    assert [i.file for i in _issues_for(ds, "read_error")] == ["train/labels/y.txt"]


@POSIX_ONLY
def test_self_referencing_file_symlink_does_not_crash(tmp_path: Path) -> None:
    """labels/z.txt -> z.txt (ELOOP) is reported (read_error or link_outside_root), never loaded."""
    root = _base_dataset(tmp_path)
    link = root / "train" / "labels" / "z.txt"
    _symlink(link, link)
    ds = load_dataset(root)
    assert list(ds.files["file"]) == ["train/labels/a.txt"]
    reported = {i.file for i in ds.issues if i.code in ("read_error", "link_outside_root")}
    assert "train/labels/z.txt" in reported


def test_classes_txt_symlink_outside_root_is_ignored(tmp_path: Path) -> None:
    """A classes.txt symlink to an outside file is not read; names are inferred instead."""
    root = build_dataset(tmp_path / "ds", DatasetSpec(["a"], {"train": {"a": [LINE]}}, class_source="none"))
    secret = write_raw(tmp_path, "outside/names.txt", "secret_name\n")
    _symlink(root / "classes.txt", secret)
    ds = load_dataset(root)
    assert ds.classes.source == INFERRED_SOURCE
    assert "secret_name" not in ds.classes.names


# --------------------------------------------------------------------------------------------
# 4. Line endings and encodings (platform independent)
# --------------------------------------------------------------------------------------------

TURKISH = ["kedi", "köpek", "çiçek", "şişe", "ığdır", "Ğ Ü Ş İ Ö Ç"]


def _raw_dataset(tmp_path: Path, files: dict[str, bytes], classes: bytes = b"a\nb\n") -> Path:
    root = tmp_path / "ds"
    write_raw(root, "classes.txt", classes)
    for name, content in files.items():
        write_raw(root, f"train/labels/{name}", content)
    return root


@pytest.mark.parametrize("content, encoding", [
    (b"0 0.5 0.5 0.2 0.2\r\n1 0.1 0.2 0.05 0.04\r\n", "utf-8"),
    (b"\xef\xbb\xbf0 0.5 0.5 0.2 0.2\n1 0.1 0.2 0.05 0.04\n", "utf-8-sig"),
    (b"\xef\xbb\xbf0 0.5 0.5 0.2 0.2\r\n1 0.1 0.2 0.05 0.04\r\n", "utf-8-sig"),
    (b"0 0.5 0.5 0.2 0.2\r1 0.1 0.2 0.05 0.04\r", "utf-8"),   # classic Mac CR-only
], ids=["crlf", "bom", "bom_crlf", "cr"])
def test_line_endings_and_bom_give_same_boxes(tmp_path: Path, content: bytes, encoding: str) -> None:
    """CRLF / BOM / CR files parse to the same two boxes as an LF file, without format errors."""
    root = _raw_dataset(tmp_path, {"x.txt": content})
    ds = load_dataset(root, LoadOptions(check_image_names=False))
    assert list(ds.boxes["class_id"]) == [0, 1]
    assert list(ds.boxes["line"]) == [1, 2]
    assert list(ds.boxes["width"]) == [0.2, 0.05]
    assert list(ds.files["encoding"]) == [encoding]
    assert not [i for i in ds.issues if i.severity is Severity.ERROR]


@pytest.mark.parametrize("encoding, newline", [("cp1254", "\n"), ("cp1254", "\r\n"),
                                               ("utf-8", "\r\n"), ("utf-8-sig", "\r\n")])
def test_turkish_classes_txt_decodes_identically(tmp_path: Path, encoding: str, newline: str) -> None:
    """cp1254 / UTF-8 (with BOM, CRLF) classes.txt with Turkish names gives exactly the same names."""
    classes = (newline.join(TURKISH) + newline).encode(encoding)
    root = _raw_dataset(tmp_path, {"x.txt": b"5 0.5 0.5 0.1 0.1\n"}, classes)
    ds = load_dataset(root, LoadOptions(check_image_names=False))
    assert ds.classes.names == TURKISH
    assert ds.classes.source == "classes.txt"


def test_cp1254_data_yaml_with_crlf(tmp_path: Path) -> None:
    """A cp1254 data.yaml with CRLF line breaks gives the Turkish names (no classes.txt)."""
    root = tmp_path / "ds"
    write_raw(root, "data.yaml", "nc: 2\r\nnames: [köpek, şişe]\r\n".encode("cp1254"))
    write_raw(root, "train/labels/x.txt", b"1 0.5 0.5 0.1 0.1\r\n")
    ds = load_dataset(root, LoadOptions(check_image_names=False))
    assert ds.classes.names == ["köpek", "şişe"]
    assert "nc_mismatch" not in _codes(ds)


# --------------------------------------------------------------------------------------------
# 5. packaging/linux/install.sh
# --------------------------------------------------------------------------------------------

SH = shutil.which("sh")
INSTALL_ONLY = pytest.mark.skipif(os.name == "nt" or SH is None, reason="install.sh runs on Linux only")


def _app_folder(parent: Path, name: str) -> Path:
    """Fake extracted release folder: install.sh + executable Searchingtih + searchingtih.png."""
    app = parent / name / "Searchingtih"
    app.mkdir(parents=True)
    shutil.copy2(INSTALL_SH, app / "install.sh")
    exe = app / "Searchingtih"
    exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    exe.chmod(0o755)
    (app / "searchingtih.png").write_bytes(b"\x89PNG\r\n\x1a\nfake-icon")
    return app


def _install(app: Path, tmp_path: Path, *args: str, xdg: str | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, XDG_DATA_HOME=str(tmp_path / "xdg") if xdg is None else xdg,
               HOME=str(tmp_path / "home"))
    return subprocess.run([SH, str(app / "install.sh"), *args], env=env, cwd=tmp_path, capture_output=True,
                          encoding="utf-8", errors="replace", timeout=60, check=False)


def _desktop(tmp_path: Path) -> Path:
    return tmp_path / "xdg" / "applications" / "searchingtih.desktop"


def _icon(tmp_path: Path) -> Path:
    return tmp_path / "xdg" / "icons" / "hicolor" / "256x256" / "apps" / "searchingtih.png"


def _exec_lines(app: Path) -> set[str]:
    """Accepted Exec lines (``pwd`` may report the logical or the physical path)."""
    paths = {str(app / "Searchingtih"), os.path.join(os.path.realpath(app), "Searchingtih")}
    return {'Exec="' + p.replace("%", "%%") + '"' for p in paths}


@INSTALL_ONLY
@pytest.mark.parametrize("folder", ["my apps", "Türkçe klasör ğüşıöç", "100% apps"])
def test_install_writes_desktop_entry(tmp_path: Path, folder: str) -> None:
    """Paths with spaces, non-ASCII and % give a quoted Exec line (% doubled) and the icon copy."""
    app = _app_folder(tmp_path / "apps", folder)
    result = _install(app, tmp_path)
    assert result.returncode == 0, result.stderr
    text = _desktop(tmp_path).read_text(encoding="utf-8")
    lines = text.splitlines()
    assert lines[0] == "[Desktop Entry]"
    exec_lines = [line for line in lines if line.startswith("Exec=")]
    assert len(exec_lines) == 1 and exec_lines[0] in _exec_lines(app)
    assert "Icon=searchingtih" in lines and "Type=Application" in lines
    assert _icon(tmp_path).read_bytes() == (app / "searchingtih.png").read_bytes()
    assert _desktop(tmp_path).stat().st_mode & 0o777 == 0o644


@INSTALL_ONLY
@pytest.mark.parametrize("folder", ['a"b', "a$b", "a\\b", "a`b", "a\nb", "a\tb"],
                         ids=["quote", "dollar", "backslash", "backtick", "newline", "tab"])
def test_install_refuses_unquotable_paths(tmp_path: Path, folder: str) -> None:
    """Paths with " $ \\ ` or control characters make the script exit non-zero without writing anything."""
    app = _app_folder(tmp_path / "apps", folder)
    result = _install(app, tmp_path)
    assert result.returncode != 0
    assert "Searchingtih:" in result.stderr
    assert not (tmp_path / "xdg").exists()


@INSTALL_ONLY
def test_install_requires_binary_next_to_script(tmp_path: Path) -> None:
    """Without an executable Searchingtih next to it, the script fails and writes nothing."""
    app = _app_folder(tmp_path / "apps", "plain")
    (app / "Searchingtih").unlink()
    result = _install(app, tmp_path)
    assert result.returncode == 1
    assert not (tmp_path / "xdg").exists()


@INSTALL_ONLY
def test_install_ignores_relative_xdg_data_home(tmp_path: Path) -> None:
    """A relative XDG_DATA_HOME is ignored (XDG spec): the entry goes to $HOME/.local/share."""
    app = _app_folder(tmp_path / "apps", "plain")
    result = _install(app, tmp_path, xdg="relative/xdg")
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "home" / ".local" / "share" / "applications" / "searchingtih.desktop").is_file()
    assert not (tmp_path / "relative").exists()


@INSTALL_ONLY
def test_install_does_not_write_through_existing_links(tmp_path: Path) -> None:
    """Symlinks already sitting at the .desktop/icon paths are replaced, their targets stay untouched."""
    app = _app_folder(tmp_path / "apps", "plain")
    victims = []
    for link in (_desktop(tmp_path), _icon(tmp_path)):
        victim = write_raw(tmp_path, f"victims/{link.name}", "keep")
        link.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(victim, link)
        victims.append(victim)
    result = _install(app, tmp_path)
    assert result.returncode == 0, result.stderr
    assert [v.read_text(encoding="utf-8") for v in victims] == ["keep", "keep"]
    assert not _desktop(tmp_path).is_symlink() and not _icon(tmp_path).is_symlink()
    assert _desktop(tmp_path).read_text(encoding="utf-8").startswith("[Desktop Entry]")


@INSTALL_ONLY
def test_install_remove_deletes_entry_and_icon(tmp_path: Path) -> None:
    """--remove deletes the .desktop file and the icon; running it again is still fine."""
    app = _app_folder(tmp_path / "apps", "my apps")
    assert _install(app, tmp_path).returncode == 0
    assert _desktop(tmp_path).is_file() and _icon(tmp_path).is_file()
    result = _install(app, tmp_path, "--remove")
    assert result.returncode == 0, result.stderr
    assert not _desktop(tmp_path).exists() and not _icon(tmp_path).exists()
    assert _install(app, tmp_path, "--remove").returncode == 0


# --------------------------------------------------------------------------------------------
# 6. QSettings IniFormat (Linux backend): single-item and empty lists survive a restart
# --------------------------------------------------------------------------------------------

_QT_APP: list[object] = []   # keeps the QApplication alive for the module


@pytest.fixture
def ini_path(tmp_path: Path) -> Path:
    """Path of a fresh INI settings file; skips when PySide6 is missing."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    if not _QT_APP:
        _QT_APP.append(QApplication.instance() or QApplication([]))
    return tmp_path / "settings.ini"


def _save_and_reload(ini: Path, state):
    """Save with one QSettings object, then restore through a new one (reads the file like a restart)."""
    from PySide6.QtCore import QSettings

    from searchingtih.gui.persistence import restore_state, save_state

    writer = QSettings(str(ini), QSettings.Format.IniFormat)
    save_state(writer, state)
    del writer
    return restore_state(QSettings(str(ini), QSettings.Format.IniFormat))


def test_ini_single_item_lists_survive_restart(ini_path: Path, tmp_path: Path) -> None:
    """One dataset + one report (stored as a plain string in INI) are restored as one-item lists;
    the JSON config (contains commas) is restored unchanged."""
    from searchingtih.gui.state import AppState

    folder = tmp_path / "veri, seti ğüş"   # comma + space + non-ASCII must not split the value
    folder.mkdir()
    report = tmp_path / "rapor, 1.html"
    state = AppState(language="en")
    state.add_dataset(folder)
    state.report_history = [report]
    restored = _save_and_reload(ini_path, state)
    assert [e.path for e in restored.datasets] == [folder.resolve()]
    assert restored.current == 0
    assert restored.report_history == [report]
    assert restored.language == "en"
    assert restored.config == state.config


def test_ini_empty_lists_survive_restart(ini_path: Path) -> None:
    """Empty dataset and report lists come back empty (no '' entry, no selection)."""
    from searchingtih.gui.state import AppState

    restored = _save_and_reload(ini_path, AppState())
    assert restored.datasets == []
    assert restored.current == -1
    assert restored.report_history == []
    assert restored.language == "tr"
