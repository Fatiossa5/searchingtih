"""Tool panels that act on an analysis result: the label check against model predictions
(Validation page) and the leakage-safe split suggestion (Basic analysis page).

Both run on demand (they read extra files or write list files) and show their outcome in place.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QMessageBox,
                               QPushButton, QSpinBox, QWidget)

from searchingtih.core.errors import SearchingtihError
from searchingtih.core.predictions import KINDS, PredictionCheckResult, PredictionOptions, check_predictions
from searchingtih.core.split_suggest import SplitOptions, SplitSuggestion, suggest_split, write_split_lists
from searchingtih.gui.pages.other_pages import MAX_TABLE_ROWS, _split_name, dataset_roots, save_rows, show_error
from searchingtih.gui.state import AppState
from searchingtih.gui.widgets.common import DataTable, panel, truncated_text
from searchingtih.gui.worker import BackgroundTask
from searchingtih.report.commands import split_balance_text
from searchingtih.report.render import check_output_path

Translate = Callable[..., str]
#: Default target shares (%) of the split suggestion; they must add up to 100.
DEFAULT_SPLIT_PCT = (80, 10, 10)


class _Busy:
    """Wait cursor for a short synchronous job."""

    def __enter__(self) -> None:
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)

    def __exit__(self, *_: object) -> None:
        QGuiApplication.restoreOverrideCursor()


def _class(result, class_id: int) -> str:
    names = result.dataset.class_names
    if class_id < 0:
        return ""
    return f"{class_id} · {names[class_id]}" if class_id < len(names) else str(class_id)


class PredictionPanel(QWidget):
    """Compare the labels with a folder of saved YOLO predictions (``save_txt save_conf``) and list
    likely mistakes: forgotten boxes, wrong classes, badly drawn boxes and boxes nothing supports."""

    def __init__(self, state: AppState, t: Translate) -> None:
        super().__init__()
        self.state, self.t = state, t
        self.check: PredictionCheckResult | None = None
        self.folder: Path | None = None           # the predictions folder of the shown check (never written to)
        self.task = BackgroundTask(self)          # large prediction folders take seconds: off the UI thread
        self.task.finished.connect(self._show_check)
        self.task.failed.connect(self._on_failed)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        frame, inner, _ = panel(t("gui.predictions.title"))
        note = QLabel(t("gui.predictions.note"))
        note.setObjectName("muted")
        note.setWordWrap(True)
        inner.addWidget(note)
        row = QHBoxLayout()
        defaults = PredictionOptions()
        self.confidence, self.match_iou = QDoubleSpinBox(), QDoubleSpinBox()
        for field, value in ((self.confidence, defaults.min_confidence), (self.match_iou, defaults.match_iou)):
            field.setDecimals(2)
            field.setRange(0.01, 1.0)
            field.setSingleStep(0.05)
            field.setValue(value)
        self.confidence.setAccessibleName(t("gui.predictions.confidence"))
        self.match_iou.setAccessibleName(t("gui.predictions.iou"))
        self.choose = QPushButton(t("gui.predictions.choose"))
        self.choose.setObjectName("primary")
        self.choose.clicked.connect(self._choose)
        row.addWidget(QLabel(t("gui.predictions.confidence")))
        row.addWidget(self.confidence)
        row.addSpacing(10)
        row.addWidget(QLabel(t("gui.predictions.iou")))
        row.addWidget(self.match_iou)
        row.addSpacing(10)
        row.addWidget(self.choose)
        row.addStretch(1)
        inner.addLayout(row)
        self.summary = QLabel()
        self.summary.setTextFormat(Qt.TextFormat.PlainText)   # names come from the data
        self.summary.setWordWrap(True)
        inner.addWidget(self.summary)
        filters = QHBoxLayout()
        self.kind = QComboBox()
        self.kind.setAccessibleName(t("gui.predictions.kind"))
        self.kind.addItem(t("gui.predictions.all_kinds"), "")
        for kind in KINDS:
            self.kind.addItem(t(f"predictions.kind.{kind}"), kind)
        self.kind.currentIndexChanged.connect(self._fill)
        self.export_button = QPushButton(t("gui.validation.export"))
        self.export_button.clicked.connect(self._export)
        filters.addWidget(self.kind)
        filters.addStretch(1)
        filters.addWidget(self.export_button)
        inner.addLayout(filters)
        self.table = DataTable()
        self.table.setAccessibleName(t("gui.predictions.title"))
        self.table.set_context(t, self._root, file_column=2)
        self.table.setMinimumHeight(220)
        inner.addWidget(self.table, 1)
        self.note = QLabel()
        self.note.setTextFormat(Qt.TextFormat.PlainText)   # names come from the data
        self.note.setObjectName("muted")
        inner.addWidget(self.note)
        outer.addWidget(frame)
        state.current_changed.connect(self._reset)
        self._reset()

    def _root(self) -> Path | None:
        entry = self.state.current_entry()
        return entry.path if entry else None

    def _reset(self) -> None:
        entry = self.state.current_entry()
        self.task.shutdown()                      # a check of the previous dataset is no longer wanted
        self.check = None
        self.choose.setEnabled(entry is not None and entry.result is not None)
        self.summary.setText("" if entry is not None and entry.result is not None else self.t("gui.predictions.need_result"))
        self._fill()

    def outcome(self) -> tuple[PredictionCheckResult | None, Path | None, bool]:
        """The shown check, its folder and whether a check is running, for :meth:`restore` after a rebuild."""
        return self.check, self.folder, self.task.busy

    def restore(self, outcome: tuple[PredictionCheckResult | None, Path | None, bool]) -> None:
        check, self.folder, running = outcome
        if check is not None:
            self._show_check(check)
        if running and self.folder is not None:
            self.start(self.folder)               # the rebuild ended it: once more

    def _choose(self) -> None:
        entry = self.state.current_entry()
        if entry is None or entry.result is None:
            return
        folder = QFileDialog.getExistingDirectory(self, self.t("gui.predictions.choose"))
        if folder:
            self.start(Path(folder))

    def _options(self, max_class_id: int) -> PredictionOptions:
        return PredictionOptions(min_confidence=round(self.confidence.value(), 2),
                                 match_iou=round(self.match_iou.value(), 2), max_class_id=max_class_id)

    def start(self, folder: Path) -> bool:
        """Check in a worker thread; the outcome appears when it is done (the window stays usable)."""
        entry = self.state.current_entry()
        if entry is None or entry.result is None:
            return False
        result, options = entry.result, self._options(entry.result.config.load.max_class_id)
        self.folder = folder
        started = self.task.start(lambda token: check_predictions(
            result.dataset, folder, options, valid_mask=result.validation.valid_mask, should_cancel=token))
        if started:
            self.choose.setEnabled(False)
            self.summary.setText(self.t("gui.predictions.running"))
        return started

    def _idle(self) -> None:
        entry = self.state.current_entry()
        self.choose.setEnabled(entry is not None and entry.result is not None)

    def _on_failed(self, key: str, params: dict) -> None:
        self._idle()
        if self.check is None:
            self.summary.setText("")
        else:                                     # the earlier check is still in the table
            self._show_check(self.check)
        show_error(self, self.t, (key, params))

    def run(self, folder: Path) -> PredictionCheckResult | None:
        """Check the selected dataset's labels against the predictions in ``folder`` (waits for the outcome)."""
        entry = self.state.current_entry()
        if entry is None or entry.result is None:
            return None
        result = entry.result
        self.folder = folder
        try:
            with _Busy():
                check = check_predictions(result.dataset, folder, self._options(result.config.load.max_class_id),
                                          valid_mask=result.validation.valid_mask)
        except SearchingtihError as exc:
            show_error(self, self.t, exc)
            return None
        self._show_check(check)
        return check

    def _show_check(self, check: PredictionCheckResult) -> None:
        self._idle()
        self.check = check
        counts = check.findings["kind"].astype(str).value_counts()
        parts = [self.t("gui.predictions.summary", files=check.n_matched_files, predictions=check.n_predictions,
                        unmatched=len(check.unmatched_prediction_files), without=check.files_without_predictions)]
        parts.append(" · ".join(f"{self.t(f'predictions.kind.{k}')}: {int(counts.get(k, 0))}" for k in KINDS))
        parts += [self.t(i.message_key, **i.params) for i in check.issues]
        self.summary.setText("\n".join(parts))
        self._fill()

    def _rows(self) -> pd.DataFrame:
        if self.check is None:
            return pd.DataFrame()
        findings = self.check.findings
        kind = self.kind.currentData()
        return findings[findings["kind"].astype(str) == kind] if kind else findings

    def _fill(self, *_: object) -> None:
        entry = self.state.current_entry()
        rows_frame = self._rows()
        if self.check is None or entry is None or entry.result is None:
            self.table.fill([], [])
            self.note.setText("")
            self.export_button.setEnabled(False)
            return
        t, result = self.t, entry.result
        rows = [[t(f"predictions.kind.{r.kind}"), _split_name(t, str(r.split)), r.file,
                 int(r.line) if r.line >= 0 else "", _class(result, int(r.class_id)), _class(result, int(r.pred_class_id)),
                 "" if pd.isna(r.confidence) else round(float(r.confidence), 3), round(float(r.iou), 3),
                 round(float(r.score), 3)] for r in rows_frame.head(MAX_TABLE_ROWS).itertuples()]
        self.table.fill([t("gui.predictions.kind"), t("report.col.split"), t("report.col.file"), t("report.col.line"),
                         t("gui.predictions.label_class"), t("gui.predictions.pred_class"),
                         t("gui.predictions.confidence_col"), t("gui.predictions.iou_col"),
                         t("gui.predictions.score")], rows)
        self.note.setText(truncated_text(t, len(rows), len(rows_frame)))
        self.export_button.setEnabled(len(rows_frame) > 0)

    def _export(self) -> None:
        roots = dataset_roots(self.state) + ([self.folder] if self.folder is not None else [])   # inputs stay intact
        save_rows(self, self.t, self._rows(), roots, "prediction_check")


class SplitPanel(QWidget):
    """Suggest a new train/val/test split that keeps duplicates and same-name files together and the
    class shares balanced, and write it as image lists plus a data.yaml outside the dataset."""

    written = Signal(str)                   # data.yaml path, for the status bar

    def __init__(self, state: AppState, t: Translate) -> None:
        super().__init__()
        self.state, self.t = state, t
        self.suggestion: SplitSuggestion | None = None
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        frame, inner, _ = panel(t("gui.split.title"))
        note = QLabel(t("gui.split.note"))
        note.setObjectName("muted")
        note.setWordWrap(True)
        inner.addWidget(note)
        row = QHBoxLayout()
        form = QFormLayout()
        self.shares = []
        for key, value in zip(("gui.split.train", "gui.split.val", "gui.split.test"), DEFAULT_SPLIT_PCT):
            box = QSpinBox()
            box.setRange(0, 100)
            box.setSuffix(" %")
            box.setValue(value)
            box.setAccessibleName(t(key))
            form.addRow(t(key), box)
            self.shares.append(box)
        row.addLayout(form)
        row.addSpacing(16)
        self.suggest_button = QPushButton(t("gui.split.suggest"))
        self.suggest_button.setObjectName("primary")
        self.suggest_button.clicked.connect(self.suggest)
        self.save_button = QPushButton(t("gui.split.save"))
        self.save_button.clicked.connect(self._save)
        row.addWidget(self.suggest_button, 0, Qt.AlignmentFlag.AlignBottom)
        row.addWidget(self.save_button, 0, Qt.AlignmentFlag.AlignBottom)
        row.addStretch(1)
        inner.addLayout(row)
        self.summary = QLabel()
        self.summary.setTextFormat(Qt.TextFormat.PlainText)   # names come from the data
        self.summary.setWordWrap(True)
        inner.addWidget(self.summary)
        tables = QHBoxLayout()
        self.sizes = DataTable()
        self.sizes.set_context(t)
        self.sizes.setAccessibleName(t("gui.split.sizes"))
        self.classes = DataTable()
        self.classes.set_context(t)
        self.classes.setAccessibleName(t("gui.split.classes"))
        self.sizes.setMinimumHeight(150)
        self.classes.setMinimumHeight(150)
        tables.addWidget(self.sizes, 1)
        tables.addWidget(self.classes, 2)
        inner.addLayout(tables)
        outer.addWidget(frame)
        state.current_changed.connect(self._reset)
        self._reset()

    def _reset(self) -> None:
        entry = self.state.current_entry()
        ready = entry is not None and entry.result is not None
        self.suggestion = None
        self.suggest_button.setEnabled(ready)
        self.save_button.setEnabled(False)
        self.summary.setText("" if ready else self.t("gui.predictions.need_result"))
        self.sizes.fill([], [])
        self.classes.fill([], [])

    def restore(self, suggestion: SplitSuggestion | None) -> None:
        """Show an earlier suggestion for the selected dataset again (after a rebuild)."""
        entry = self.state.current_entry()
        if suggestion is not None and entry is not None and entry.result is not None:
            self.suggestion = suggestion
            self._show(entry.result, suggestion)
            self.save_button.setEnabled(True)

    def suggest(self) -> SplitSuggestion | None:
        """Compute the suggestion for the selected dataset with the chosen shares."""
        entry = self.state.current_entry()
        if entry is None or entry.result is None:
            return None
        train, val, test = (box.value() for box in self.shares)
        if train + val + test != 100:
            show_error(self, self.t, ("gui.split.sum_error", {"total": train + val + test}))
            return None
        result = entry.result
        try:
            options = SplitOptions(train_frac=train / 100, val_frac=val / 100, test_frac=test / 100,
                                   seed=result.config.algorithms.seed)
            with _Busy():
                self.suggestion = suggest_split(result, options)
        except SearchingtihError as exc:
            show_error(self, self.t, exc)
            return None
        self._show(result, self.suggestion)
        self.save_button.setEnabled(True)
        return self.suggestion

    def _show(self, result, suggestion: SplitSuggestion) -> None:
        t, q = self.t, suggestion.quality
        lines = [t("gui.split.moved", moved=suggestion.n_moved, total=len(suggestion.assignment)),
                 t("gui.split.leakage", before=q.n_cross_split_groups_current, after=q.n_cross_split_groups_suggested),
                 split_balance_text(t, q)]
        lines += [t(i.message_key, **i.params) for i in suggestion.issues]
        self.summary.setText("\n".join(lines))
        sizes = suggestion.split_sizes
        self.sizes.fill([t("report.col.split"), t("report.col.label_files"), t("report.col.label_files_pct"),
                         t("gui.split.target")],
                        [[_split_name(t, split), int(r.n_images), round(float(r.images_pct), 1),
                          round(float(r.target_pct), 1)] for split, r in sizes.iterrows()])
        splits = [split for split in sizes.index if f"n_{split}" in suggestion.class_distribution.columns]
        headers = [t("report.col.class")] + [t("gui.split.objects_in", split=_split_name(t, s)) for s in splits] + \
                  [t("gui.split.share_in", split=_split_name(t, s)) for s in splits]
        rows = []
        for class_id, r in suggestion.class_distribution.iterrows():
            rows.append([_class(result, int(class_id))] + [int(r[f"n_{s}"]) for s in splits] +
                        [round(float(r[f"{s}_pct"]), 1) for s in splits])
        self.classes.fill(headers, rows)

    def _save(self) -> None:
        entry = self.state.current_entry()
        if entry is None or entry.result is None or self.suggestion is None:
            return
        folder = QFileDialog.getExistingDirectory(self, self.t("gui.split.save"))
        if not folder:
            return
        issues = []
        try:
            # write_split_lists refuses the analysed dataset itself (with its own message); no other loaded
            # dataset may be written into either
            check_output_path(Path(folder) / "data.yaml", [root for root in dataset_roots(self.state)
                                                           if root != entry.path])
            try:
                paths = write_split_lists(entry.result, self.suggestion, Path(folder), issues=issues)
            except SearchingtihError as exc:
                if exc.code != "split_output_exists":
                    raise
                if not self._confirm_overwrite(exc.params.get("path", "")):
                    return                       # the user kept the existing files: nothing to report
                paths = write_split_lists(entry.result, self.suggestion, Path(folder), overwrite=True, issues=issues)
        except SearchingtihError as exc:
            show_error(self, self.t, exc)
            return
        except OSError:
            show_error(self, self.t, ("gui.error.save_failed", {"path": folder}))
            return
        extra = [self.t(i.message_key, **i.params) for i in issues]
        self.summary.setText("\n".join([self.summary.text(), self.t("gui.split.written", path=str(paths["data"]))] + extra))
        self.written.emit(str(paths["data"]))

    def _confirm_overwrite(self, path: str) -> bool:
        box = QMessageBox(QMessageBox.Icon.Question, self.t("gui.split.save"),
                          self.t("gui.split.overwrite", path=path), parent=self)
        yes = box.addButton(self.t("gui.split.overwrite_yes"), QMessageBox.ButtonRole.AcceptRole)
        box.addButton(self.t("gui.common.cancel"), QMessageBox.ButtonRole.RejectRole)
        box.exec()
        return box.clickedButton() is yes
