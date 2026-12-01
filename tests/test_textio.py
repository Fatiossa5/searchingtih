"""Tests for searchingtih.core.textio (encoding detection and size/binary guards)."""

from __future__ import annotations

from pathlib import Path

import pytest

from searchingtih.core.textio import BinaryFileError, FileTooLargeError, decode_bytes, read_text
from tests.fixtures.synthetic import write_raw


def test_plain_utf8() -> None:
    """Plain UTF-8 bytes decode as utf-8."""
    result = decode_bytes("0 0.5 0.5 0.1 0.1\n".encode("utf-8"))
    assert result.encoding == "utf-8"
    assert result.text == "0 0.5 0.5 0.1 0.1\n"


def test_utf8_bom_is_stripped() -> None:
    """A UTF-8 BOM is detected and removed from the text."""
    result = decode_bytes(b"\xef\xbb\xbfkedi\n")
    assert result.encoding == "utf-8-sig"
    assert result.text == "kedi\n"
    assert not result.text.startswith("﻿")


@pytest.mark.parametrize("codec", ["utf-16-le", "utf-16-be"])
def test_utf16_with_bom(codec: str) -> None:
    """UTF-16 with a BOM (either endianness) decodes despite containing NUL bytes."""
    bom = b"\xff\xfe" if codec.endswith("le") else b"\xfe\xff"
    result = decode_bytes(bom + "köpek\nşemsiye\n".encode(codec))
    assert result.encoding == "utf-16"
    assert result.text.splitlines() == ["köpek", "şemsiye"]


def test_cp1254_turkish() -> None:
    """Turkish text in cp1254 (invalid as UTF-8) falls back to cp1254."""
    result = decode_bytes("şemsiye\nığdır\nİstanbul\n".encode("cp1254"))
    assert result.encoding == "cp1254"
    assert result.text.splitlines() == ["şemsiye", "ığdır", "İstanbul"]


def test_latin1_last_resort() -> None:
    """Bytes undefined in cp1254 (0x81) fall through to latin-1."""
    result = decode_bytes(b"\x81abc")
    assert result.encoding == "latin-1"
    assert result.text == "\x81abc"


def test_nul_without_bom_is_binary() -> None:
    """NUL bytes without a UTF-16 BOM are treated as binary content."""
    with pytest.raises(BinaryFileError):
        decode_bytes(b"0 0.5\x00 0.5 0.1 0.1")


def test_empty_bytes() -> None:
    """Empty input decodes to an empty string."""
    assert decode_bytes(b"").text == ""


def test_read_text_size_limit(tmp_path: Path) -> None:
    """A file exactly at the limit is read; one byte more raises FileTooLargeError."""
    path = write_raw(tmp_path, "a.txt", b"x" * 10)
    assert read_text(path, 10).text == "x" * 10
    with pytest.raises(FileTooLargeError):
        read_text(path, 9)


def test_read_text_binary(tmp_path: Path) -> None:
    """read_text propagates BinaryFileError for NUL-containing files."""
    path = write_raw(tmp_path, "b.txt", b"\x00\x01\x02")
    with pytest.raises(BinaryFileError):
        read_text(path, 100)


def test_read_text_missing_file(tmp_path: Path) -> None:
    """A missing file raises OSError (the loader converts it into read_error)."""
    with pytest.raises(OSError):
        read_text(tmp_path / "nope.txt", 100)
