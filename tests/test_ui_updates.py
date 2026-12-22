"""Fast start, image/label counts, friendly recommendations, page width, theme transition, taskbar icon."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

from searchingtih.core.advisor.recommendation import Recommendation  # noqa: E402
from searchingtih.core.config import AlgorithmSelection, AnalysisConfig  # noqa: E402
from searchingtih.core.issues import Severity  # noqa: E402
from searchingtih.core.loader import load_dataset  # noqa: E402
from searchingtih.core.options import LoadOptions  # noqa: E402
from searchingtih.core.pipeline import run_analysis  # noqa: E402
from searchingtih.gui import main_window as main_window_module  # noqa: E402
from searchingtih.gui import titlebar  # noqa: E402
from searchingtih.gui.main_window import NAV_INDEX, MainWindow, summary_of  # noqa: E402
from searchingtih.gui.persistence import _summary  # noqa: E402
from searchingtih.gui.pictures import app_icon  # noqa: E402
from searchingtih.gui.settings_dialog import SettingsDialog  # noqa: E402
from searchingtih.gui.state import AppState  # noqa: E402
from searchingtih.gui.theme import DARK_UI, LIGHT_UI, mix_color  # noqa: E402
from searchingtih.gui.widgets.animation import set_reduced_motion  # noqa: E402
from searchingtih.i18n import Translator  # noqa: E402
from searchingtih.report.render import render_html  # noqa: E402
from tests.fixtures.synthetic import DatasetSpec, build_dataset  # noqa: E402

FAST = AnalysisConfig(algorithms=AlgorithmSelection(enabled=()))
BOX = "0 0.5 0.5 0.2 0.2"
_APP = QApplication.instance() or QApplication([])


@pytest.fixture
def uneven(tmp_path: Path) -> Path:
    """Three images but two label files in train; one of each in val."""
    root = build_dataset(tmp_path / "ds", DatasetSpec(["a", "b"], {"train": {"t1": [BOX], "t2": [BOX]},
                                                                  "val": {"v1": [BOX]}}))
    image = next(root.rglob("t1.jpg"))
    (image.parent / "extra.jpg").write_bytes(b"")
    return root


@pytest.fixture
def window(uneven: Path):
    state = AppState(FAST, "en")
    entry = state.add_dataset(uneven)
    entry.result, entry.status = run_analysis(uneven, FAST), "done"
    entry.summary = summary_of(entry.result)
    window = MainWindow(state)
    window.resize(1300, 800)
    window.show()
    _APP.processEvents()
    yield window
    set_reduced_motion(False)
    window.close()
    window.deleteLater()
    _APP.processEvents()


def _spin(done, timeout_s: float = 10.0) -> None:
    end = time.monotonic() + timeout_s
    while not done():
        assert time.monotonic() < end, "timed out"
        _APP.processEvents()
        time.sleep(0.002)


# ------------------------------------------------------------------------------------------ start-up
def test_window_opens_without_the_numeric_and_chart_libraries() -> None:
    """Loading them made the first start take many seconds; only the analysis and charts need them."""
    code = ("import sys, searchingtih.gui.app, searchingtih.gui.main_window;"
            "print([m for m in ('scipy', 'sklearn', 'matplotlib') if m in sys.modules])")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                          cwd=Path(__file__).parents[1])
    assert done.stdout.strip() == "[]"


# ------------------------------------------------------------------------------------------ image and label counts
def test_images_and_label_files_are_counted_separately(uneven: Path) -> None:
    dataset = load_dataset(uneven)
    assert (dataset.num_images, dataset.num_label_files) == (4, 3)
    assert {name: s.n_images for name, s in dataset.splits.items()} == {"train": 3, "valid": 1}


def test_image_count_is_unknown_when_images_are_not_listed(uneven: Path) -> None:
    """With the file-name check off nothing is claimed about the images."""
    assert load_dataset(uneven, LoadOptions(check_image_names=False)).num_images is None


def test_images_kept_elsewhere_are_unknown_not_zero(uneven: Path) -> None:
    """Labels directly in the split folder with the images in a shared folder: "0 images" would be wrong."""
    labels = uneven / "flat" / "train"
    labels.mkdir(parents=True)
    (labels / "a.txt").write_text(BOX, encoding="utf-8")
    assert load_dataset(uneven / "flat").num_images is None
    (labels / "a.jpg").write_bytes(b"")
    assert load_dataset(uneven / "flat").num_images == 1


def test_counts_are_shown_apart_in_every_view(window: MainWindow) -> None:
    result = window.state.current_entry().result
    table = window.basic_page.split_table
    assert [table.item(0, c).text() for c in (1, 2)] == ["3", "2"]
    assert [table.item(2, c).text() for c in (1, 2)] == ["4", "3"]               # total row
    assert [window.datasets_page.splits.item(0, c).text() for c in (1, 2)] == ["3", "2"]
    assert window._history_info(window.state.current_entry())[0] == "4 images · 3 labels · 2 classes"
    assert "Label files" in render_html(result, "en")


def test_summary_saved_by_an_older_version_is_still_shown(window: MainWindow) -> None:
    """Older versions stored the number of label files as "images"."""
    entry = window.state.current_entry()
    entry.summary = _summary({"images": 7, "classes": 2, "score": 50.0})
    assert window._history_info(entry) == ("7 labels · 2 classes", "Readiness 50")


# ------------------------------------------------------------------------------------------ recommendations
def test_report_recommendations_have_a_suggestion_and_no_alarm_words(uneven: Path) -> None:
    result = run_analysis(uneven, FAST)
    assert result.recommendations
    page = render_html(result, "tr")
    section = page[page.index('<section id="recommendations"'):page.index('<section id="model"')]
    assert section.count("Öneri:") >= 1 and "Neden:" in section
    assert not any(word in section for word in ("Uyarı", "Hata", "✖", "▲"))


def _recommendation(root: Path, code: str):
    return next((r for r in run_analysis(root, FAST).recommendations if r.code == code), None)


def test_images_without_a_label_file_count_as_background(tmp_path: Path) -> None:
    """Training uses them as background, so no further ones are suggested."""
    root = build_dataset(tmp_path / "ds", DatasetSpec(["a"], {"train": {f"t{i}": [BOX] for i in range(6)},
                                                             "val": {"v": [BOX]}}))
    assert _recommendation(root, "add_background_images") is not None
    folder = next(root.rglob("t1.jpg")).parent
    for i in range(6):
        (folder / f"empty{i}.jpg").write_bytes(b"")
    assert _recommendation(root, "add_background_images") is None
    assert _recommendation(root, "too_many_background_images").params["percent"] == 50.0


def test_few_images_with_many_objects_get_an_image_target(tmp_path: Path) -> None:
    """The suggestion names the condition that was missed, not only the object count."""
    boxes = [f"0 {0.05 + 0.03 * i:.2f} 0.5 0.02 0.2" for i in range(30)]
    root = build_dataset(tmp_path / "ds", DatasetSpec(["a"], {"train": {f"t{i}": boxes for i in range(12)},
                                                             "val": {f"v{i}": boxes for i in range(2)}}))
    rec = _recommendation(root, "low_eval_support")
    assert rec.params["split_count"] == 60 and str(rec.params["min_images"]) in Translator("en").t(rec.tip_key, **rec.params)


def test_bad_line_count_belongs_to_the_listed_files(tmp_path: Path) -> None:
    """A zero-size box does not make training skip its image: its line is not part of that recommendation."""
    root = build_dataset(tmp_path / "ds", DatasetSpec(["a"], {
        "train": {"bad": ["9 0.5 0.5 0.1 0.1"], "zero": ["0 0.5 0.5 0 0.1"], "ok": [BOX]}, "val": {"v": [BOX]}}))
    rec = _recommendation(root, "fix_corrupt_labels")
    assert (rec.n_files, rec.params["bad_lines"]) == (1, 1)


def test_every_recommendation_has_message_tip_and_reason_in_both_languages() -> None:
    for language in ("tr", "en"):
        translator = Translator(language)
        codes = {key.split(".")[1] for key in translator._catalog if key.startswith("rec.")} - {"category", "level"}
        assert len(codes) > 25
        for code in codes:
            rec = Recommendation(code, "splits", Severity.INFO)
            assert all(translator.has(key) for key in (rec.message_key, rec.tip_key, rec.reason_key,
                                                      *(f"rec.{code}.{part}" for part in ("short", "do", "chip")))), code


# ------------------------------------------------------------------------------------------ algorithms page
@pytest.mark.parametrize("width", [1920, 1536, 1366, 1130])
@pytest.mark.parametrize("language", ["tr", "en"])
def test_algorithms_page_never_scrolls_sideways(real_font, window: MainWindow, width: int, language: str) -> None:
    window.state.set_language(language)
    window.resize(width, 800)
    window._go(NAV_INDEX["algorithms"])
    for card in window.dashboard._cards:
        window.dashboard._on_focus(card.algorithm_id)
        for _ in range(5):
            _APP.processEvents()
        area = window.pages.widget(NAV_INDEX["algorithms"])
        assert area.horizontalScrollBar().maximum() == 0


def test_algorithms_page_fits_a_very_narrow_area_and_goes_back(window: MainWindow) -> None:
    page = window.dashboard
    page._arrange(600)
    assert page._cards_grid.itemAtPosition(0, 2) is None and page._cards_grid.itemAtPosition(3, 1) is not None
    page._arrange(1200)
    assert page._cards_grid.itemAtPosition(0, 3).widget() is page._cards[3]
    assert page._cards_grid.itemAtPosition(3, 1) is None


# ------------------------------------------------------------------------------------------ theme transition
def test_theme_change_is_one_fade_of_all_windows(window: MainWindow, monkeypatch) -> None:
    """Window (with the open settings) and title bars follow one clock; nothing is left over afterwards."""
    steps: list[float] = []
    monkeypatch.setattr(titlebar, "blend", lambda old, new, p: steps.append(p) or
                        (old, new) == (DARK_UI, LIGHT_UI) or pytest.fail("wrong palettes"))
    painted: list[object] = []
    monkeypatch.setattr(titlebar, "paint_widget", lambda *args: painted.append(args))
    dialog = SettingsDialog("en", window.t, window, theme="dark", palette=window.palette_)
    dialog.show()
    window._change_look(lambda: window.state.set_theme("light"), dialog)
    transition = window._transition
    assert {cover.parentWidget() for cover in transition._covers} == {window}           # the settings are part of the window
    assert window.palette_ == LIGHT_UI and not painted and not steps      # title bar waits for the fade
    _spin(lambda: window._transition is None)
    assert steps == sorted(steps) and steps[-1] == 1.0 and len(steps) > 2
    _APP.sendPostedEvents(None, 0)
    from searchingtih.gui.widgets.theme_fade import _Cover
    assert not [c for w in (window, dialog) for c in w.findChildren(_Cover) if c.isVisible()]
    dialog.close()


def test_quick_theme_changes_end_with_the_last_choice(window: MainWindow) -> None:
    for theme in ("light", "dark", "light"):
        window._change_look(lambda value=theme: window.state.set_theme(value))
        _APP.processEvents()
    _spin(lambda: window._transition is None)
    assert window.palette_ == LIGHT_UI


def test_reduced_motion_changes_the_theme_at_once(window: MainWindow) -> None:
    window.state.set_prefs(True, True)
    window._change_look(lambda: window.state.set_theme("light"))
    assert window._transition is None and window.palette_ == LIGHT_UI


def test_closing_during_the_fade_is_safe(window: MainWindow) -> None:
    window._change_look(lambda: window.state.set_theme("light"))
    _APP.processEvents()
    window.close()
    assert window._transition is None


def test_title_bar_colors_are_mixed_evenly() -> None:
    assert mix_color("#000000", "#ffffff", 0.0) == "#000000"
    assert mix_color("#000000", "#ffffff", 1.0) == "#ffffff"
    assert mix_color("#102030", "#304050", 0.5) == "#203040"


# ------------------------------------------------------------------------------------------ taskbar icon
def test_window_class_gets_the_application_icon(window: MainWindow, monkeypatch) -> None:
    """Windows shows the class icon while the window is busy: it must not be the generic one."""
    calls: list[tuple[int, int]] = []

    class Function:
        def __init__(self, function) -> None:
            self.function = function

        def __call__(self, *args):
            return self.function(*args)

    user32 = type("U", (), {"SetClassLongPtrW": Function(lambda hwnd, index, icon: calls.append((index, icon))),
                            "GetSystemMetrics": Function(lambda _: 32)})()
    monkeypatch.setattr(titlebar, "_native", lambda: True)
    monkeypatch.setattr(titlebar.ctypes, "windll", type("W", (), {"user32": user32})(), raising=False)
    if not hasattr(app_icon().pixmap(16, 16).toImage(), "toHICON"):
        pytest.skip("Windows only")
    titlebar.set_class_icon(window, app_icon())
    assert [index for index, _ in calls] == [-14, -34] and all(icon for _, icon in calls)


def test_labels_of_the_settings_rows_wrap(window: MainWindow) -> None:
    labels = [w for w in window.dashboard.findChildren(QLabel) if w.buddy() is not None]
    assert labels and all(label.wordWrap() for label in labels)
    assert main_window_module.app_icon is app_icon
