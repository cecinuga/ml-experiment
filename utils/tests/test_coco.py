"""Reading COCO: a label file in pieces, and downloads over a bad connection. The only server is one of this file's."""

from __future__ import annotations

import http.client
import io
import json
import os
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from stwm_utils import coco


@pytest.mark.parametrize("chunk", [1, 7, 1 << 20])
def test_a_label_file_is_read_in_pieces(tmp_path, chunk):
    """The items of the wanted lists come out whole, wherever the pieces cut the text."""
    data = {"info": {"a": [1, {"b": "]"}]}, "images": [{"id": 1}, {"id": 22, "name": "a, \"b\" }"}], "empty": [],
            "skipped": [{"id": 3}], "annotations": [{"id": 4.5}]}
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        z.writestr("a.json", json.dumps(data))
    items = list(coco.stream_json(tmp_path / "a.zip", "a.json", ("images", "annotations", "empty"), chunk))
    assert items == [("images", x) for x in data["images"]] + [("annotations", x) for x in data["annotations"]]


def test_outlines():
    assert coco.polygons({"counts": [1, 2], "size": [3, 4]}) == []                      # a crowd
    rings = coco.polygons([[0, 0, 4, 0, 4, 3], [1, 1]])                                 # the second is no area
    assert len(rings) == 1 and rings[0].dtype == np.float32 and rings[0].tolist() == [[0, 0], [4, 0], [4, 3]]


@pytest.mark.parametrize("error", [TimeoutError("slow"), http.client.IncompleteRead(b"half", 100)])
def test_a_broken_download_is_tried_again(monkeypatch, error):
    answers, waits = [error, error, b"photo"], []

    class Answer(io.BytesIO):
        def read(self):
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

    monkeypatch.setattr(coco.urllib.request, "urlopen", lambda url, timeout: Answer())
    monkeypatch.setattr(coco.time, "sleep", waits.append)
    assert coco.photo_bytes("val", 7) == b"photo" and waits == [1, 2]
    answers[:] = [error] * 4
    with pytest.raises(type(error)):
        coco.photo_bytes("val", 7)


FILE = bytes(range(256)) * 40                                           # what the server has, 10,240 bytes


@pytest.fixture
def server(monkeypatch):
    """A server on this machine that notes what it is asked for. `cuts` are the bytes after which it hangs up."""
    class Handler(BaseHTTPRequestHandler):
        def answer(self, body: bytes, status: int) -> None:
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Last-Modified", "Mon, 01 Jan 2018 00:00:00 GMT")
            self.end_headers()

        def do_HEAD(self):
            self.answer(FILE, 200)

        def do_GET(self):
            web.asked.append(start := int(self.headers["Range"].removeprefix("bytes=").removesuffix("-")))
            body = FILE[start:] if web.ranges else FILE
            self.answer(body, 206 if web.ranges else 200)
            self.wfile.write(body[:web.cuts.pop(0) if web.cuts else None])

        def log_message(self, *args):
            pass

    web = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    web.asked, web.cuts, web.ranges, web.url = [], [], True, f"http://127.0.0.1:{web.server_port}/labels.zip"
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr(coco.time, "sleep", lambda s: None)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    yield web
    web.shutdown()
    web.server_close()


def test_a_broken_archive_goes_on_where_it_was(tmp_path, server):
    server.cuts = [3000, 0, 0, 1000, 0, 0]                                  # never three times in a row without a byte
    path = coco.fetch(server.url, tmp_path / "raw" / "labels.zip", tries=3)
    assert path.read_bytes() == FILE and server.asked == [0, 3000, 3000, 3000, 4000, 4000, 4000]
    assert coco.fetch(server.url, path) == path and len(server.asked) == 7  # it is there: the server is not asked
    assert [p.name for p in path.parent.iterdir()] == ["labels.zip"]


def test_the_next_run_goes_on_where_the_last_one_stopped(tmp_path, server):
    path, part = tmp_path / "labels.zip", tmp_path / "labels.zip.part"
    server.cuts = [5000, 0, 0]
    with pytest.raises(ConnectionError, match="broke off at 5000 of 10240 bytes"):
        coco.fetch(server.url, path, tries=2)
    assert not path.exists() and part.read_bytes() == FILE[:5000]           # half a file never gets the final name
    server.cuts.clear()
    assert coco.fetch(server.url, path).read_bytes() == FILE and server.asked[-1] == 5000
    path.rename(part)                                                       # stopped after the last byte
    server.asked.clear()
    assert coco.fetch(server.url, path).read_bytes() == FILE and server.asked == []


def test_a_piece_that_can_not_be_used_is_not(tmp_path, server):
    path, part = tmp_path / "labels.zip", tmp_path / "labels.zip.part"
    part.write_bytes(b"an older file")
    os.utime(part, (1e9, 1e9))                                              # from 2001, the server's file is from 2018
    assert coco.fetch(server.url, path).read_bytes() == FILE and server.asked == [0]
    path.unlink()
    part.write_bytes(FILE + b"longer")
    assert coco.fetch(server.url, path).read_bytes() == FILE and server.asked == [0, 0]
    path.unlink()
    part.write_bytes(FILE[:700])
    server.ranges = False                                                   # a server that always sends the whole file
    assert coco.fetch(server.url, path).read_bytes() == FILE and server.asked == [0, 0, 700]
