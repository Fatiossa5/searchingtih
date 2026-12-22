# Searchingtih

[Türkçe](README.md) | **English**

A desktop / command-line tool that analyses and validates object detection datasets (YOLO, COCO, Pascal VOC,
CreateML, CSV, TFRecord) **by reading label files only**, and produces reasoned recommendations.

**[⬇ Download the Windows and Linux app](https://github.com/Fatiossa5/searchingtih/releases/latest)** — no Python installation needed.

**Quick start**

1. Extract the archive and open the app in the `Searchingtih` folder (Windows: `Searchingtih.exe`, Linux: `./Searchingtih`).
2. The app starts in Turkish: click the gear icon at the top right and choose **English** under "Arayüz dili".
3. Drag the main folder of your dataset (the one containing `train/`, `valid/` or `images/`, `labels/`) onto the window.
4. Press **Start Analysis**; the readiness score and recommendations open on the **Results** tab.

![Results page](docs/images/results_en.png)

*Example: the score is 88, but 2 priority recommendations keep the level at "Almost ready".*

## Screenshots

> Taken on a synthetic traffic dataset (980 label files, 8 classes, a few deliberate labelling mistakes).

| Basic Analysis | Algorithms |
|---|---|
| ![Basic Analysis: training advice, training command and images/labels per split](docs/images/basic_en.png) | ![Algorithm selection and parameters](docs/images/algorithms_en.png) |

| Validation | Feedback |
|---|---|
| ![Validation: invalid label lines with file and line number](docs/images/validation_en.png) | ![Feedback: topic, stars, message and attachments](docs/images/feedback_en.png) |

## Purpose and core principle

Searchingtih finds dataset problems before training (corrupt labels, class imbalance, leakage between splits,
small objects, position bias, etc.).

- The only files read are label/annotation files (see [Supported label formats](#supported-label-formats)),
  `classes.txt` and `data.yaml` (`data.yml`, `dataset.yaml`, `dataset.yml` are also accepted).
- **Image files are never opened.** Only image *file names* are taken from directory listings (to find images
  without labels / labels without images); this can be switched off (`--no-image-check` or the Algorithms page).
  The one exception has nothing to do with datasets: a picture you attach yourself on the **Feedback** page gets a
  small preview.
- YAML is read exclusively with `yaml.safe_load`; folder walks never leave the dataset root
  (symbolic links / junctions are not followed).
- **Nothing is ever written into the dataset folder:** reports, JSON/CSV exports, split lists and the result
  cache always go outside the dataset; a target inside it is rejected.

As a consequence the tool knows nothing about pixel content, image quality or the real resolution
(see [Known limitations](#known-limitations)).

## Supported folder layouts

Two layouts are supported (folder names are matched case-insensitively):

```text
Split-first (Roboflow style)       Type-first (Ultralytics style)
dataset/                           dataset/
├── data.yaml / classes.txt        ├── data.yaml / classes.txt
├── train/                         ├── images/
│   ├── images/                    │   ├── train/
│   └── labels/                    │   └── val/
├── valid/                         └── labels/
│   ├── images/                        ├── train/
│   └── labels/                        └── val/
└── test/        (optional)
```

- Split names: `train` / `training`, `valid` / `val` / `validation`, `test` / `testing`.
- A missing `test` split is only an info note; a missing `train` or `valid` split is a warning.
- If a split folder has no `labels/` subfolder, labels are looked for directly in the split folder; the two
  layouts may also be mixed.
- Class name priority: `classes.txt` → `names` in `data.yaml` (list or `{id: name}` mapping) → if neither
  exists, inferred from the labels (placeholder names `class_0`, `class_1`, …).

## Supported label formats

The format is detected automatically. If the dataset has YOLO `.txt` labels, YOLO is used; otherwise the formats
below are tried in order. All are converted internally to YOLO coordinates (normalized center/size), so every
analysis, algorithm and the report work the same way. The format used is shown on the Datasets page and in the report.

| Format | Files | Note |
|---|---|---|
| YOLO | `labels/*.txt`, `data.yaml` / `classes.txt` | Native format |
| Pascal VOC | One `.xml` per image (in the split folder or in `annotations/`) | Class names from the XML; order from `classes.txt` if present |
| COCO | `_annotations.coco.json` (one `.json` per split) | Class names from `categories`; Roboflow's empty super-category entry is skipped |
| CreateML | `_annotations.createml.json` | No image size in the file; boxes are scaled with a default **640×640** (`load.createml_image_size` setting) and a warning is shown |
| TensorFlow CSV | `_annotations.csv` (`filename,width,height,class,xmin,ymin,xmax,ymax`) | A row with an empty class = background image |
| TFRecord | `*.tfrecord` + `*label_map.pbtxt` | Embedded image bytes are never decoded; only label fields are read |

- The split folder layout is the same as for YOLO (`train/`, `valid/`, `test/`); Roboflow exports open directly.
- Images and labels are counted separately: images by file name (never opened). For multi-image files the
  "label files" count is the number of image records in them.
- For multi-image files (COCO, CreateML, CSV, TFRecord), findings show the image name and the object's position in
  that image; unreadable entries are listed with the file name and entry/row number.
- XML files containing `DOCTYPE`/`ENTITY` are rejected for safety; the size limit for multi-image files is the
  `load.max_annotation_file_bytes` setting (default 512 MB, at most 2 GB).

## Features

- **Validation:** malformed lines, unknown class ids, coordinates outside `[0, 1]`, zero/negative sizes, boxes
  extending beyond the image border, exact and near duplicate boxes (high IoU, same class), conflicting labels
  (high IoU, different class), unused classes, empty label files (background images), unmatched label/image
  names. Images Ultralytics would silently skip during training are counted separately.
- **Distribution:** class and split distributions, imbalance ratio, boxes per image, distribution shift
  between splits.
- **Position and size:** position bias of box centers, share of small/tiny objects, size and aspect-ratio
  distributions (for pixel values see the resolution limitation).
- **Leakage and duplicates:** a signature is computed from label *content* to find identical label files in
  different splits (probable leakage) and duplicates within one split; exact and coarse (rounded) match levels,
  plus identical file names across splits. Images are not compared.
- **Selectable ML algorithms** (on label features; list them with `python -m searchingtih algorithms`):

  | Id | Algorithm | What it is good for |
  |---|---|---|
  | `kmeans` | K-Means | Clusters box sizes by IoU; anchor suggestions for anchor-based models (YOLOv5/v7), size diversity for anchor-free ones (YOLOv8/11). |
  | `density` | DBSCAN / HDBSCAN | Finds the number of clusters itself; reveals where objects concentrate (static cameras, roads, conveyor belts). |
  | `isolation_forest` | Isolation Forest | Finds boxes whose size, shape or position is very different from the rest, likely drawn wrongly. |
  | `lof` | Local Outlier Factor | Finds boxes whose size/shape is inconsistent with the other boxes of their class. |
  | `pca` | PCA | Fast, deterministic 2-D map of images by their label features. |
  | `tsne` | t-SNE | Groups images with similar label content on a 2-D map (works on a sample). |
  | `umap` | UMAP | Like t-SNE but faster; requires the optional `umap-learn` package. |
  | `gmm` | Gaussian Mixture | Reveals classes that appear at several distinct scales (near/far). |

  Default selection: `kmeans`, `isolation_forest`, `lof`, `pca`. Parameters and the random seed can be changed
  on the Algorithms page. If one algorithm fails (e.g. its package is not installed) the others still run.
- **Recommendation engine:** every recommendation has a level (priority, could be better, good to know), a
  category (data quality, leakage, splits, balance, size, position, background, outliers), an observation, a
  **suggestion** of what to do, a **reason** and the related files. Thresholds live in
  `searchingtih/core/advisor/rules.yaml`.
- **Model and parameter advice:** YOLO11 (or YOLOv8) model size, `imgsz`, batch (exact value if GPU memory is
  given, otherwise a range), epoch range, patience and Ultralytics arguments that differ from the defaults;
  every decision is shown with its reason. This advice is a rule-based **starting point**, not a guarantee of the
  best result. The **Copy training command** button on the Basic Analysis and Results pages copies a ready
  `yolo detect train …` command with this advice to the clipboard (epochs = upper end of the suggested range;
  `batch=-1` when no GPU memory is given). A dataset path containing characters a shell could interpret
  (`$ % ! ( ) & ; | < > ' "` etc.) is replaced by the placeholder `DATASET_FOLDER/data.yaml`; settings with
  such a value are left out of the command.
- **Readiness score (0–100):** one explainable number for "is this dataset ready to train?". The score starts
  at 100; priority, improvement and informational recommendations, invalid boxes, files training would skip, class imbalance, classes
  with few objects, leakage, split distribution shift, a missing `valid` split and too few images each subtract a
  capped penalty. Levels: Ready to train (≥ 85), Almost ready (≥ 65), Room for improvement (≥ 40), Needs fixes first; with any
  priority recommendation the level is at best "Almost ready". All weights and thresholds live in the
  `readiness:` section of `rules.yaml`. The score and its reasons appear on the Results page, in the history
  list, in the CLI output, in the JSON export and at the top of the HTML report.
- **Since the last analysis:** when a dataset was analysed before, the Results page shows the change in label file,
  object, class and bad-line counts, resolved/new recommendations and the readiness score difference. Classes
  are matched by name, not by id (a re-export may renumber them).
- **Label-error hunting with model predictions (no images):** run your trained model with Ultralytics
  `save_txt=True save_conf=True`; the predictions in the resulting `labels/` folder
  (`class x_center y_center width height confidence`) are matched to the labels by file name, and suspicious
  labels are ranked by a suspicion score in these kinds: **missed label** (a confident prediction matching no
  box), **wrong class**, **poor box location** (weak overlap with the same class) and **spurious label** (a box
  no prediction overlaps). Defaults: minimum confidence 0.5, match IoU 0.5. In the app on the Validation page,
  on the command line with the `predictions` command.
- **Leakage-safe, class-balanced split suggestion:** proposes a new train/val/test assignment that always keeps
  duplicate label groups and files with the same name in the same split and balances class shares (iterative
  stratification adapted to groups); leakage groups and the largest class-share deviation are shown before and
  after. The dataset is **neither moved nor modified**: `train.txt` / `val.txt` / `test.txt` (absolute image
  paths) and a `data.yaml` pointing to them are written to a folder **outside** the dataset. In the app on the
  Basic Analysis page, on the command line with the `split` command.
- **JSON / CSV export:** for scripts, CI or Excel. JSON is one summary file (stable key order, `NaN` → `null`);
  the CSV folder holds `findings.csv`, `class_distribution.csv`, `split_summary.csv`, `recommendations.csv`,
  `leakage_groups.csv`, `size_buckets.csv` and the algorithm tables. CSV files are UTF-8 with BOM so Excel shows
  Turkish characters correctly; cells starting with `= + - @` get a leading `'` so they never run as formulas.
  In the app on the Reports page, on the command line with `analyze --json FILE --csv FOLDER`.
- **HTML report:** a single file that opens offline; Turkish or English. It is kept minimal: the readiness score and
  key numbers on top, then one line per topic (what was found, which classes, what to do). Full explanations,
  reasons, file lists and tables open on click. Light / dark / system theme can be switched in the report, and the
  charts follow it.
- **Multi-dataset comparison:** several datasets are compared by overview figures, class distributions and
  distribution distances (Jensen-Shannon). Classes are matched by **name**, not by id; synonyms
  (`pedestrian=person`) can be defined.
- **Languages:** Turkish and English (GUI, report and CLI).

## Installing from source

Skip this section if you downloaded the ready-made app. The command line and the UMAP algorithm are not part of that
app; install from source to use them. Requirement: **Python 3.10 or newer**.

```bash
git clone https://github.com/Fatiossa5/searchingtih.git
```

Windows (PowerShell):

```powershell
cd searchingtih
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[gui]"
# Optional: UMAP algorithm (also installs numba)
python -m pip install -e ".[gui,umap]"
```

Linux / macOS:

```bash
cd searchingtih
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[gui]"
# Optional: UMAP algorithm
python -m pip install -e ".[gui,umap]"
```

- `[gui]` installs PySide6 for the desktop app. For the command line only, `pip install -e .` is enough.
- Alternative: `python -m pip install -r requirements.txt` (dependencies including the GUI; the package itself is
  not installed, run commands from the project folder with `python -m searchingtih …`).
- For development: `python -m pip install -e ".[gui,dev]"` or `-r requirements-dev.txt` (pytest).

## Running

### Desktop app (GUI)

```bash
python -m searchingtih
```

Running without arguments opens the app (if PySide6 is not installed the help text is printed).

- **Tabs (top bar):** Datasets, Basic Analysis, Validation, Algorithms, Results, Compare, Reports.
- **Getting started:** with no dataset loaded a welcome screen opens; folders are added with the `+` or **Load Dataset** button,
  `Ctrl+O` or by **dragging and dropping** them onto the window. Result pages show an empty state that says what
  to do while there is nothing to show (add a folder / analyse).
- **History (left list):** analysed datasets are remembered between sessions. Each row shows a summary (image,
  label file and class counts, readiness score) and the date of the last analysis. Right-click menu: **Analyse again**,
  **Open folder**, **Copy path**, **Remove from list** (also deletes its stored result).
- **Background analysis:** the analysis runs in a separate process, so the window stays smooth even on large
  datasets; that process also writes the result cache. With **Continue in background** on the
  analysis animation (or with the animation switched off in Settings) the window stays usable; progress is shown
  in the top bar and in the history row. When it finishes, a short notice ("Show results") slides in at the top right; if the
  window is in the background the taskbar alerts. `Esc` cancels the analysis.
- **Algorithm selection:** each algorithm is a card; clicking anywhere on a card selects or deselects it and
  shows its parameters. The card says when the algorithm helps and what one of its findings means; an algorithm
  whose package is not installed shows the install command. Cards, parameters and the **Start Analysis** button fit
  on one screen; in a small window the button stays fixed at the bottom.
- **Results page:** at the top the readiness score (ring), the reasons that lower it most, the object size shares and
  the key counts; below them the class distribution (donut / bars), the number of findings and the duration of each
  algorithm, and the results table. At the bottom are tabs: Recommendations, Model suggestion, Position and size,
  Objects per image, Data leakage. Clicking a file name in a recommendation shows the file in its folder; the file
  list can be copied or exported.
- **Tables:** right-click a findings table for **Copy row**, **Copy file path**, **Show in folder**. The Validation
  page has a search over file names/descriptions and filters by finding code, severity and split; every filtered
  row can be exported as CSV or as a file list (`.txt`, one file per line).
- **Class details:** double-clicking a class row on the Basic Analysis page shows that class's counts per split,
  box sizes, size groups, edge/position statistics, an object-centre heatmap and its validation findings in one
  window.
- **Settings:** every analysis setting (checks, thresholds, algorithms, loading/saving a JSON settings file) is in
  one place, the **Algorithms** page. The Settings panel (gear icon, `Ctrl+,`) slides in from the right and only holds interface preferences: theme
  (light / dark / system; also the sun–moon–screen switch in the top bar), language, show the animation in the middle
  during an analysis (when off, the analysis runs in the background right away) and reduce animations. Changes apply as soon as they are made; there is no
  OK button. On Windows the window title bar takes the colors of the chosen theme too. The colors,
  sizes and animations of the interface are in `docs/ARAYUZ.md`.
- **Feedback:** the speech bubble at the top right (`Ctrl+8`) opens the feedback page: topic, part, stars, message and
  up to 5 files (10 MB each; chosen, dropped or pasted). **Send** delivers the message and the files straight to the
  developer over the internet; no other program opens. Only what you enter on the page, the files you attach (17 MB in
  total) and the version of the application are sent, and nothing before you press **Send**. A Google Apps Script
  passes the message on (`packaging/feedback_service/Code.gs`). Name
  and e-mail are optional; the e-mail is only used to reply to you. Pasted screenshots are kept in `~/.searchingtih/feedback`; those
  older than a day are deleted when the application starts.
  Design: `docs/GORUS_ONERILER.md`.

Keyboard shortcuts:

| Shortcut | Action |
|---|---|
| `Ctrl+O` | Add a dataset folder |
| `F5` | Analyse the selected dataset |
| `Ctrl+E` | Create the HTML report (the comparison report on the Compare tab) |
| `Ctrl+,` | Settings |
| `Ctrl+1` … `Ctrl+7` | Tabs (left to right) |
| `Ctrl+8` | Feedback |
| `Esc` | Cancel the running analysis |

#### Result cache

The app stores the result of every analysis in the per-user data folder (`cache/` under Qt's
`AppLocalDataLocation`; on Windows `%LOCALAPPDATA%\Searchingtih\cache`, on Linux usually
`~/.local/share/Searchingtih/cache`).

- When a dataset is opened again and its files did not change, the result is shown from the cache **without
  re-analysing**. "Unchanged" is decided by a fingerprint of the tool version, the settings and the file listing
  of the dataset root: size and modification time of non-image files, **only the name** of images (images are
  never opened, not even stat-ed).
- If files changed, the dataset is marked "Files changed" in the history and the result pages say it is out of
  date; clicking it analyses again (the dataset selected when the app starts is analysed again automatically). The old result is used for the "Since the last analysis" comparison.
- The format is JSON plus compressed `.npz` arrays (`allow_pickle=False`); **no pickle**. Corrupt entries are
  deleted and the dataset is analysed again. The 30 most recently used datasets are kept. Nothing is written into
  the dataset.
- The cache exists only in the desktop app; the command line always analyses.

### Command line (CLI)

When the package is installed, the `searchingtih` command can be used instead of `python -m searchingtih`.

```bash
python -m searchingtih --version
python -m searchingtih algorithms [--lang tr|en]       # list algorithms and their descriptions
python -m searchingtih analyze <dataset> [options]
python -m searchingtih compare <set1> <set2> [...] [options]
python -m searchingtih predictions <dataset> <predictions_folder> [options]
python -m searchingtih split <dataset> [options]
```

After writing the report, `analyze` also prints the readiness score and the reasons that lowered it.

`analyze` options:

| Option | Description |
|---|---|
| `--out FILE` | Report file (default: `<dataset>_report.html` in the current folder) |
| `--lang {tr,en}` | Report language (default `tr`) |
| `--config FILE` | JSON settings file (see `--save-config`) |
| `--save-config FILE` | Write the effective settings as JSON (only after a successful analysis) |
| `--algorithms a,b,…` | Comma-separated algorithm ids; `none` skips the algorithms |
| `--image-size WxH` | Real image resolution, e.g. `1920x1080` |
| `--imgsz N` | Planned training image size (default 640) |
| `--gpu-vram GB` | GPU memory (for the batch advice) |
| `--balance {median,half_max,ratio}` | Class balancing target |
| `--no-image-check` | Do not list image file names; the image count shows "–" |
| `--no-leakage` | Skip the leakage analysis |
| `--json FILE` | Also write a machine-readable JSON summary |
| `--csv FOLDER` | Also write the result tables as CSV files into this folder |
| `--quiet` | No progress output |

`compare` options:

| Option | Description |
|---|---|
| `paths` | Two or more dataset root folders |
| `--out FILE` | Report file (default: `comparison_report.html`) |
| `--alias NAME=TARGET` | Class synonym, e.g. `pedestrian=person` (repeatable) |
| `--image-size WxH` | Real image resolution for all datasets, e.g. `1920x1080` |
| `--lang {tr,en}` | Report language |
| `--quiet` | No progress output |

`compare` does not run the algorithms and uses default settings (no `--config`); without `--image-size`
pixel values rely on the 640×640 assumption.

`predictions` options (predictions folder: the `labels/` folder of an Ultralytics `save_txt=True save_conf=True` run):

| Option | Description |
|---|---|
| `--min-confidence X` | Ignore predictions below this confidence (default 0.5) |
| `--match-iou X` | IoU that counts as the same box (default 0.5) |
| `--csv FILE` | Write every finding to a CSV file |
| `--limit N` | Number of findings printed (default 20) |
| `--lang {tr,en}` | Output language |

`split` options:

| Option | Description |
|---|---|
| `--out FOLDER` | Write `train.txt` / `val.txt` / `test.txt` and `data.yaml` to this folder (must be outside the dataset); without it only the summary is printed |
| `--train`, `--val`, `--test` | Split shares (default 0.8 / 0.1 / 0.1; must sum to 1, `--test 0` for no test split) |
| `--seed N` | Seed for the order of equally sized groups (default 0) |
| `--overwrite` | Replace existing list files in `--out` |
| `--lang {tr,en}` | Output language |

Examples:

```bash
python -m searchingtih analyze D:/data/cars --out cars_report.html
python -m searchingtih analyze D:/data/cars --lang en --image-size 1920x1080 --gpu-vram 8 \
    --algorithms kmeans,isolation_forest,lof,pca --balance median
python -m searchingtih analyze D:/data/cars --json cars.json --csv cars_tables
python -m searchingtih predictions D:/data/cars runs/detect/predict/labels --csv suspects.csv
python -m searchingtih split D:/data/cars --out D:/splits/cars --train 0.8 --val 0.1 --test 0.1
python -m searchingtih compare D:/data/setA D:/data/setB --alias pedestrian=person
```

Exit codes: `0` success, `1` user error (e.g. unknown algorithm, unwritable output), `2` usage error. The report
and exported files cannot be written inside the dataset folder (for `predictions` also the predictions folder)
or over the settings file.

## Settings file

All settings can be kept in one JSON file (sections: `load`, `validation`, `distribution`, `geometry`,
`leakage`, `advisor`, `algorithms`, `run_leakage`):

```bash
python -m searchingtih analyze <dataset> --save-config settings.json   # save the effective settings
python -m searchingtih analyze <other_set> --config settings.json      # reuse them
```

Options given explicitly on the command line override the values in the file. Unknown fields and invalid
values are rejected. The same file can be loaded and saved in the app on the Algorithms page.

## Tests

```powershell
# Windows
.venv\Scripts\python -m pytest
```

```bash
# Linux / macOS
.venv/bin/python -m pytest
```

Tests build synthetic datasets with `tests/fixtures/synthetic.py`; no real dataset is needed.

## Desktop app (Windows / Linux)

Prebuilt versions are on the [Releases](https://github.com/Fatiossa5/searchingtih/releases/latest) page.

**Windows:** extract `Searchingtih-vX.Y.Z-windows-x64.zip` and run `Searchingtih\Searchingtih.exe`. That file is
a small launcher: once it has been opened from inside its folder it can be moved or copied anywhere (e.g. to the
desktop) and still finds the application. The application itself is in `app\`; `app\Searchingtih.exe` does not
run without the `_internal` folder next to it, so do not move it on its own. The app is not digitally signed, so
Windows may show "Windows protected your PC" the first time: choose **More info → Run anyway**. You can check your
download against `SHA256SUMS.txt` on the Releases page (`Get-FileHash <file>`).

**Linux** (x86_64, glibc 2.35+: Ubuntu 22.04, Debian 12, Fedora 36 and newer):

```bash
tar -xzf Searchingtih-vX.Y.Z-linux-x86_64.tar.gz
./Searchingtih/Searchingtih          # start
./Searchingtih/install.sh            # optional: add it to the application menu (no root needed)
./Searchingtih/install.sh --remove   # remove the menu entry
```

`install.sh` writes the menu entry and icon to your user folder (`~/.local/share`) only. If you move the
folder, run the script again from its new place. If X11 reports "Qt platform plugin xcb", install the
missing system library: `sudo apt install libxcb-cursor0` (Fedora: `sudo dnf install xcb-util-cursor`).

To build it yourself (from the project root; on Windows a `.venv` with the GUI dependencies is required, the
Linux script creates `.venv` when it is missing):

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build_app.ps1
```

```bash
bash packaging/build_app.sh
```

The output is the `dist/Searchingtih/` folder (one folder, no console; on Windows the launcher `Searchingtih.exe`
and the application folder `app\`); the Linux script also produces
`dist/Searchingtih-vX.Y.Z-linux-<arch>.tar.gz`. On every `vX.Y.Z` tag, GitHub Actions builds both platforms,
runs a short start-up test and attaches the files to a draft release.

## Project structure and layers

```text
searchingtih/
├── core/          # analysis engine (no GUI/report dependency)
│   ├── discovery.py, class_names.py, parser.py, loader.py   # folder discovery, class names, label parsing
│   ├── validation.py, distribution.py, geometry.py, leakage.py
│   ├── algorithms/  # selectable ML algorithms + registry
│   ├── advisor/     # recommendation rules, model advice, readiness score, diff to the previous analysis, rules.yaml
│   ├── predictions.py, split_suggest.py   # label-error hunting with predictions, leakage-safe split suggestion
│   ├── cache.py     # result cache (JSON + npz, no pickle)
│   ├── compare.py, pipeline.py, config.py, options.py
├── report/        # HTML report (Jinja2 templates, recommendation digest, matplotlib charts), JSON/CSV export, training command
├── gui/           # PySide6 desktop app
├── i18n/          # tr.json / en.json translations
└── cli.py         # command line
tests/             # pytest tests
packaging/         # PyInstaller spec, build scripts, feedback script (feedback_service/)
docs/              # interface design guides and screenshots
```

Dependency direction: `gui → report → core` and `cli → report → core`. `core` never imports `gui`, `PySide6` or
`report`; `i18n` may be used by every layer. The core produces no user-facing text: errors and findings are
carried as keys (`SearchingtihError(key, …)`, `Issue(code, …)`) and translated by the GUI and report via `i18n`.

## Extending

### New algorithm

1. Write a module under `searchingtih/core/algorithms/` defining an `Algorithm` subclass decorated with
   `@register` (`id`, `order`, `ParamSpec` parameters, `requires` / `pip_name` for an optional package).
2. Import the module in `searchingtih/core/algorithms/__init__.py` (registration happens on import).
3. Add `algo.<id>.name`, `algo.<id>.desc` and `algo.<id>.finding` keys, plus `param.<name>` keys for new
   parameters, to both `tr.json` and `en.json`.
4. Add tests (with a synthetic dataset).

### New recommendation rule

1. Write a function returning a list of `Recommendation` in `searchingtih/core/advisor/rules_quality.py` or
   `rules_dataset.py`, decorated with `@rule("<rule_id>")`.
2. Put thresholds in `rules.yaml`, not in code, and read them via `ctx.rules[...]`.
3. Add the `rec.<code>` (observation), `rec.<code>.tip` (suggestion) and `rec.<code>.why` (reason) keys to both
   locale files, plus `rec.<code>.short` (short title) and `rec.<code>.do` (short action) for the report's single
   line; the tags in that line come from the `rec.<code>.chip` template (`what: how much`).

## Known limitations

- **Images are not opened:** pixel content, blur, exposure, truly duplicated images and the image resolution
  cannot be detected. Leakage/duplicate detection relies on label content only; unlabelled (background) images
  are not part of that comparison.
- **Resolution:** if the real resolution is not given (`--image-size` or the Algorithms page), **640×640 is assumed**
  for pixel quantities; the report states this assumption.
- **Recommendations are rule-based:** model/parameter advice and the readiness score are a starting point and
  should be confirmed by training results.
- **The prediction check is a list of suspects, not a verdict:** results depend on the quality of the model.
  Ultralytics writes no file for an image without detections, so label files without a prediction file are
  counted separately and never reported as spurious; prediction files are accepted in YOLO text format only.
- **The split suggestion finds image paths by directory listing:** label files whose image is not found are left
  out of the list files with a warning; without an image folder no lists can be written. Duplicate detection is
  based on label content, so identical images with different labels cannot be grouped together.
- **Object detection (box) labels only:** semantic segmentation masks (`.png`) are image files and are never
  read; classification (folder structure) and OCR (PaddleOCR) datasets have no boxes and are outside the scope
  of these analyses.
- **No PDF report**; only HTML reports are produced.
- **Windows Defender:** when a folder is read for the first time, real-time scanning of many small label files
  can slow the analysis noticeably; later runs are faster.
- The `umap` algorithm does not run unless `umap-learn` is installed (the report says so). The prebuilt
  Windows/Linux app does not include this package; use the Python installation for UMAP.
- `rules.yaml` thresholds (including the readiness score weights) can only be changed by editing the packaged
  file; no other rules file can be passed via the CLI or the settings file.
- **Log file:** the desktop app writes warnings and errors to `~/.searchingtih/searchingtih.log`.

## License

[MIT](LICENSE)
