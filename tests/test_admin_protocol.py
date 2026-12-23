"""Line reader, request parsing and writer."""

from __future__ import annotations

import json
import os

import pytest

from bioauth.admin import protocol
from bioauth.admin.protocol import EndOfInput, LineReader, ProtocolError, Writer, parse_request


@pytest.fixture
def pipe():
    r, w = os.pipe()
    yield r, w
    for fd in (r, w):
        try:
            os.close(fd)
        except OSError:
            pass


def test_lines_partial_and_eof(pipe):
    r, w = pipe
    reader = LineReader(r, limit=100)
    os.write(w, b"a\nbb\nc")
    assert reader.read_line(0.1) == b"a"
    assert reader.read_line(0.1) == b"bb"
    assert reader.read_line(0.02) is None
    os.write(w, b"c\n\npartial")
    assert reader.read_line(0.1) == b"cc"
    assert reader.read_line(0.1) == b""
    os.close(w)
    with pytest.raises(EndOfInput):
        reader.read_line(0.1)


def test_limit_and_bounded_buffer(pipe):
    r, w = pipe
    reader = LineReader(r, limit=10)
    os.write(w, b"x" * 10 + b"\n" + b"y" * 1000)
    assert reader.read_line(0.1) == b"x" * 10
    with pytest.raises(ProtocolError):
        reader.read_line(0.1)
    assert len(reader._buf) == 11


@pytest.mark.parametrize(
    "line",
    [
        b"",
        b"nonsense",
        b"\xff\xfe",
        b"[1]",
        b'"x"',
        b"{}",
        b'{"cmd":"status"}',
        b'{"id":1}',
        b'{"id":0,"cmd":"status"}',
        b'{"id":true,"cmd":"status"}',
        b'{"id":1.0,"cmd":"status"}',
        b'{"id":"1","cmd":"status"}',
        b'{"id":1,"cmd":5}',
        b'{"id":1,"cmd":"status","x":NaN}',
        b'{"id":1,"cmd":"status","x":Infinity}',
        b'{"id":1,"cmd":"status","x":1e999}',
        b'{"id":1,"id":2,"cmd":"status"}',
        b'{"id":1,"cmd":"status","c":{"a":1,"a":2}}',
        b'{"id":1,"cmd":"status","x":' + b"[" * 60000,
        b'{"id":1,"cmd":"status","x":' + b"9" * 5000 + b"}",
    ],
)
def test_malformed(line):
    with pytest.raises(ProtocolError):
        parse_request(line)


def test_parse():
    assert parse_request(b'{"id":3,"cmd":"set_service","enabled":true}') == (
        3,
        "set_service",
        {"enabled": True},
    )


def test_writer(pipe):
    r, w = pipe
    out = Writer(w, limit=100)
    assert out.send({"id": 1, "ok": True})
    assert json.loads(os.read(r, 100)) == {"id": 1, "ok": True}
    with pytest.raises(ValueError):
        out.send({"x": "y" * 200})
    with pytest.raises(ValueError):
        out.send({"x": float("nan")})
    os.close(r)
    assert not out.send({"id": 2}) and out.broken


def test_writer_full_pipe_drops_frames_and_gives_up(pipe):
    r, w = pipe
    out = Writer(w, limit=protocol.MAX_ANSWER, timeout=0.05)
    try:
        while True:
            os.write(w, b"x" * 65536)
    except BlockingIOError:
        pass
    assert not out.send({"event": "frame"}, droppable=True) and not out.broken
    assert not out.send({"id": 1}) and out.broken
