# Third-party notices

Searchingtih itself is MIT-licensed (see `LICENSE`). It depends on these packages, which are
installed separately (or bundled in the optional Windows build) under their own licenses:

| Package | License | Used for |
|---|---|---|
| numpy, pandas, scipy, scikit-learn | BSD-3-Clause | analysis and algorithms |
| matplotlib | Matplotlib license (PSF-based) | charts |
| PyYAML | MIT | `data.yaml` and rules |
| Jinja2, MarkupSafe | BSD-3-Clause | HTML reports |
| PySide6 / Qt for Python (optional `gui` extra) | LGPL-3.0 | desktop interface |
| umap-learn (optional `umap` extra) | BSD-3-Clause | UMAP embedding |

## PySide6 / Qt (LGPL-3.0)

The desktop interface uses PySide6, licensed under the GNU Lesser General Public License v3
(<https://www.gnu.org/licenses/lgpl-3.0.html>). Source code: <https://code.qt.io/cgit/pyside/pyside-setup.git/>.
The Windows build made with `packaging/build_app.ps1` is a one-folder build: the Qt/PySide6
libraries are separate files in that folder and can be replaced with other compatible versions.
