"""Analysis engine. Must stay free of GUI and report imports (see CLAUDE.md)."""

from searchingtih.core.errors import SearchingtihError
from searchingtih.core.issues import Issue, Severity
from searchingtih.core.loader import load_dataset
from searchingtih.core.options import LoadOptions
from searchingtih.core.models import Dataset

__all__ = ["Dataset", "Issue", "LoadOptions", "SearchingtihError", "Severity", "load_dataset"]
