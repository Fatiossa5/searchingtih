"""Safe, encoding-tolerant text reading for small metadata and label files."""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path

from searchingtih.core.issues import Issue, Severity

# Tried in order after BOM detection. latin-1 accepts every byte sequence, so it always succeeds.
FALLBACK_ENCODINGS: tuple[str, ...] = ("utf-8", "cp1254", "latin-1")


class FileTooLargeError(Exception):
    """Raised when a file exceeds the configured byte limit."""


class BinaryFileError(Exception):
    """Raised when a supposedly textual file contains NUL bytes (binary content)."""


@dataclass(frozen=True)
class DecodedText:
    """Decoded file content together with the encoding that worked."""

    text: str
    encoding: str


def _bom_less_utf16(data: bytes) -> str | None:
    """Detect BOM-less UTF-16 text by its NUL pattern (ASCII content → every other byte is 0)."""
    if len(data) < 2 or len(data) % 2:
        return None
    half = len(data) // 2
    if data[1::2].count(0) >= 0.9 * half and data[0::2].count(0) == 0:
        return "utf-16-le"
    if data[0::2].count(0) >= 0.9 * half and data[1::2].count(0) == 0:
        return "utf-16-be"
    return None


def decode_bytes(data: bytes) -> DecodedText:
    """Decode raw bytes, honouring BOMs and falling back through common encodings.

    Args:
        data: Raw file content.

    Returns:
        The decoded text and the encoding used.

    Raises:
        BinaryFileError: If the content looks binary (NUL bytes without a UTF-16 BOM).
    """
    if data.startswith(b"\xef\xbb\xbf"):
        return DecodedText(data[3:].decode("utf-8", errors="replace"), "utf-8-sig")
    if data.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):  # must precede the UTF-16 check
        return DecodedText(data.decode("utf-32", errors="replace"), "utf-32")
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return DecodedText(data.decode("utf-16", errors="replace"), "utf-16")
    if b"\x00" in data:
        bom_less = _bom_less_utf16(data)
        if bom_less is None:
            raise BinaryFileError
        return DecodedText(data.decode(bom_less, errors="replace"), bom_less)
    for encoding in FALLBACK_ENCODINGS[:-1]:
        try:
            return DecodedText(data.decode(encoding), encoding)
        except UnicodeDecodeError:
            continue
    return DecodedText(data.decode(FALLBACK_ENCODINGS[-1]), FALLBACK_ENCODINGS[-1])


def read_bytes(path: Path, max_bytes: int) -> bytes:
    """Read a regular file with a size guard (see :func:`read_text` for the raised errors).

    On POSIX the file is opened non-blocking (and never as a controlling terminal): opening a FIFO
    named like a label file would otherwise wait forever for a writer. The type check right after
    opening rejects it; regular files are then switched back to blocking reads.
    """
    nonblock = getattr(os, "O_NONBLOCK", 0)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOCTTY", 0) | nonblock
    with os.fdopen(os.open(path, flags), "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise OSError(f"not a regular file: {path.name}")
        if nonblock:
            os.set_blocking(handle.fileno(), True)   # some network file systems honour O_NONBLOCK
        if info.st_size > max_bytes:
            raise FileTooLargeError
        # Size the buffer from fstat: read(max_bytes + 1) would allocate ~max_bytes for every tiny file.
        data = handle.read(info.st_size + 1)
    if len(data) > max_bytes:  # the file grew after fstat
        raise FileTooLargeError
    return data


def read_text(path: Path, max_bytes: int) -> DecodedText:
    """Read and decode a regular text file with a size guard.

    Args:
        path: File to read.
        max_bytes: Maximum allowed size in bytes.

    Returns:
        The decoded content.

    Raises:
        FileTooLargeError: If the file is larger than ``max_bytes``.
        BinaryFileError: If the file looks binary.
        OSError: If the file cannot be read or is not a regular file (FIFO, device, …).
    """
    return decode_bytes(read_bytes(path, max_bytes))


def read_text_or_issue(path: Path, max_bytes: int, split: str | None, file: str,
                       binary: bool = False) -> DecodedText | bytes | Issue:
    """Like :func:`read_text`, but converts every failure into an :class:`Issue`.

    Args:
        path: File to read.
        max_bytes: Maximum allowed size in bytes.
        split: Split name for the issue context (``None`` for dataset-level files).
        file: Display path of the file for the issue context.
        binary: Return the raw bytes instead of decoded text.

    Returns:
        The decoded content, or an ``ERROR`` issue describing why it could not be read.
    """
    try:
        return read_bytes(path, max_bytes) if binary else read_text(path, max_bytes)
    except FileTooLargeError:
        return Issue("file_too_large", Severity.ERROR, split=split, file=file, params={"limit": max_bytes})
    except BinaryFileError:
        return Issue("binary_file", Severity.ERROR, split=split, file=file)
    except OSError as exc:
        return Issue("read_error", Severity.ERROR, split=split, file=file,
                     params={"reason": exc.strerror or str(exc)})
