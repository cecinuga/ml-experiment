"""Reading COCO: a label file in pieces, and a photo over a bad connection. Nothing is downloaded."""

from __future__ import annotations

import http.client
import io
import json
import zipfile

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
