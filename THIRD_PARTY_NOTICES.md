# Third-party notices

Searchingtih itself is MIT-licensed (see `LICENSE`). It depends on these packages, which are
installed separately (or bundled in the optional Windows and Linux builds) under their own licenses:

| Package | License | Used for |
|---|---|---|
| numpy, pandas, scipy, scikit-learn | BSD-3-Clause | analysis and algorithms |
| matplotlib | Matplotlib license (PSF-based) | charts |
| PyYAML | MIT | `data.yaml` and rules |
| Jinja2, MarkupSafe | BSD-3-Clause | HTML reports |
| PySide6 / Qt for Python (optional `gui` extra) | LGPL-3.0 | desktop interface |
| OpenSSL 3 (only in the Windows and Linux builds) | Apache-2.0 | HTTPS for the feedback page |
| umap-learn (optional `umap` extra) | BSD-3-Clause | UMAP embedding |

## PySide6 / Qt (LGPL-3.0)

The desktop interface uses PySide6, licensed under the GNU Lesser General Public License v3
(<https://www.gnu.org/licenses/lgpl-3.0.html>). Source code: <https://code.qt.io/cgit/pyside/pyside-setup.git/>.
The Windows build (`packaging/build_app.ps1`) and the Linux build (`packaging/build_app.sh`) are
one-folder builds: the Qt/PySide6 libraries are separate files (`.dll` / `.so`) in that folder and can be
replaced with other compatible versions. Both builds include the texts of the LGPL-3.0, the GPL-3.0 and the
Apache-2.0 (`packaging/licenses/`) in their `licenses` folder, together with this file and `LICENSE`.
