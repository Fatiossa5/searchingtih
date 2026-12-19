# Searchingtih

[Türkçe](README.md) | **English**

A desktop / command-line tool that analyses and validates object detection datasets (YOLO, COCO, Pascal VOC,
CreateML, CSV, TFRecord) **by reading label files only**, and produces reasoned recommendations.

**[⬇ Download the Windows and Linux app](https://github.com/Fatiossa5/searchingtih/releases/latest)** — no Python installation needed.

![Results page](docs/images/results_en.png)

## Screenshots

> Taken on a synthetic traffic dataset (980 label files, 8 classes, a few deliberate labelling mistakes).

| Basic Analysis | Algorithms |
|---|---|
| ![Basic Analysis: training advice and images/labels per class](docs/images/basic_en.png) | ![Algorithm selection and parameters](docs/images/algorithms_en.png) |

| Validation |
|---|
| ![Validation: invalid label lines with file and line number](docs/images/validation_en.png) |

## Purpose and core principle

Searchingtih finds dataset problems before training (corrupt labels, class imbalance, leakage between splits,
small objects, position bias, etc.).

- The only files read are label/annotation files (see [Supported label formats](#supported-label-formats)),
  `classes.txt` and `data.yaml` (`data.yml`, `dataset.yaml`, `dataset.yml` are also accepted).
- **Image files are never opened.** Only image *file names* are taken from directory listings (to find images
  without labels / labels without images); this can be switched off (`--no-image-check` or the settings).
- YAML is read exclusively with `yaml.safe_load`; folder walks never leave the dataset root
  (symbolic links / junctions are not followed).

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
  in the settings. If one algorithm fails (e.g. its package is not installed) the others still run.
- **Recommendation engine:** every recommendation has a severity, a category (data quality, leakage, splits,
  balance, size, position, background, outliers), a **reason** and the related files. Thresholds live in
  `searchingtih/core/advisor/rules.yaml`.
- **Model and parameter advice:** YOLO11 (or YOLOv8) model size, `imgsz`, batch (exact value if GPU memory is
  given, otherwise a range), epoch range, patience and Ultralytics arguments that differ from the defaults;
  every decision is shown with its reason. This advice is a rule-based **starting point**, not a guarantee of the
  best result.
- **HTML report:** a single file that opens offline; Turkish or English.
- **Multi-dataset comparison:** several datasets are compared by overview figures, class distributions and
  distribution distances (Jensen-Shannon). Classes are matched by **name**, not by id; synonyms
  (`pedestrian=person`) can be defined.
- **Languages:** Turkish and English (GUI, report and CLI).

## Installation

Requirement: **Python 3.10 or newer**.

Windows (PowerShell):

```powershell
cd <project-folder>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[gui]"
# Optional: UMAP algorithm (also installs numba)
python -m pip install -e ".[gui,umap]"
```

Linux / macOS:

```bash
cd <project-folder>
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

Running without arguments opens the app (if PySide6 is not installed the help text is printed). Sidebar:
Datasets, Basic Analysis, Validation, Algorithms, Results, Compare, Reports. The analysis runs in the background and can be
cancelled; the settings dialog can load and save a JSON settings file.

### Command line (CLI)

When the package is installed, the `searchingtih` command can be used instead of `python -m searchingtih`.

```bash
python -m searchingtih --version
python -m searchingtih algorithms [--lang tr|en]       # list algorithms and their descriptions
python -m searchingtih analyze <dataset> [options]
python -m searchingtih compare <set1> <set2> [...] [options]
```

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
| `--no-image-check` | Do not compare image file names |
| `--no-leakage` | Skip the leakage analysis |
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

Examples:

```bash
python -m searchingtih analyze D:/data/cars --out cars_report.html
python -m searchingtih analyze D:/data/cars --lang en --image-size 1920x1080 --gpu-vram 8 \
    --algorithms kmeans,isolation_forest,lof,pca --balance median
python -m searchingtih compare D:/data/setA D:/data/setB --alias pedestrian=person
```

Exit codes: `0` success, `1` user error (e.g. unknown algorithm, unwritable output), `2` usage error. The report
cannot be written inside the dataset folder or over the settings file.

## Settings file

All settings can be kept in one JSON file (sections: `load`, `validation`, `distribution`, `geometry`,
`leakage`, `advisor`, `algorithms`, `run_leakage`):

```bash
python -m searchingtih analyze <dataset> --save-config settings.json   # save the effective settings
python -m searchingtih analyze <other_set> --config settings.json      # reuse them
```

Options given explicitly on the command line override the values in the file. Unknown fields and invalid
values are rejected. The same file can be loaded and saved from the GUI settings dialog.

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

**Windows:** extract `Searchingtih-vX.Y.Z-windows-x64.zip` and run `Searchingtih\Searchingtih.exe`.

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

The output is the `dist/Searchingtih/` folder (one folder, no console); the Linux script also produces
`dist/Searchingtih-vX.Y.Z-linux-<arch>.tar.gz`. On every `vX.Y.Z` tag, GitHub Actions builds both platforms,
runs a short start-up test and attaches the files to a draft release.

## Project structure and layers

```text
searchingtih/
├── core/          # analysis engine (no GUI/report dependency)
│   ├── discovery.py, class_names.py, parser.py, loader.py   # folder discovery, class names, label parsing
│   ├── validation.py, distribution.py, geometry.py, leakage.py
│   ├── algorithms/  # selectable ML algorithms + registry
│   ├── advisor/     # recommendation rules, model advice, rules.yaml
│   ├── compare.py, pipeline.py, config.py, options.py
├── report/        # HTML report (Jinja2 templates, matplotlib charts)
├── gui/           # PySide6 desktop app
├── i18n/          # tr.json / en.json translations
└── cli.py         # command line
tests/             # pytest tests
packaging/         # PyInstaller spec and build script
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
3. Add the `rec.<code>` (message) and `rec.<code>.why` (reason) keys to both locale files.

## Known limitations

- **Images are not opened:** pixel content, blur, exposure, truly duplicated images and the image resolution
  cannot be detected. Leakage/duplicate detection relies on label content only; unlabelled (background) images
  are not part of that comparison.
- **Resolution:** if the real resolution is not given (`--image-size` or the settings), **640×640 is assumed**
  for pixel quantities; the report states this assumption.
- **Recommendations are rule-based:** model/parameter advice is a starting point and should be confirmed by
  training results.
- **Object detection (box) labels only:** semantic segmentation masks (`.png`) are image files and are never
  read; classification (folder structure) and OCR (PaddleOCR) datasets have no boxes and are outside the scope
  of these analyses.
- **No PDF report**; only HTML reports are produced.
- **Windows Defender:** when a folder is read for the first time, real-time scanning of many small label files
  can slow the analysis noticeably; later runs are faster.
- The `umap` algorithm does not run unless `umap-learn` is installed (the report says so).
- `rules.yaml` thresholds can only be changed by editing the packaged file; no other rules file can be passed via
  the CLI or the settings file.
- **Log file:** the desktop app writes warnings and errors to `~/.searchingtih/searchingtih.log`.

## License

[MIT](LICENSE)
