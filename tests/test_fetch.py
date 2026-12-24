"""Exercise the complete fetch path without any live requests."""

import io
import json
import traceback
from zipfile import ZipFile

import pytest

from training import fetch as dataset

_SECRET = "fake-credential"
_URL = "https://app.roboflow.com/ds/example?key=signed-url-secret"


class Response(io.BytesIO):
    def __init__(self, status, data=b"", location=None):
        super().__init__(data)
        self.status = status
        self.location = location

    def getheader(self, name):
        assert name == "Location"
        return self.location


def mock_requests(monkeypatch, *responses):
    calls = []
    replies = iter(responses)

    class Connection:
        def __init__(self, host, timeout):
            self.host = host

        def request(self, method, path, headers):
            calls.append((self.host, method, path, headers))

        def getresponse(self):
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return reply

        def set_debuglevel(self, level):
            assert level == 0

        def close(self):
            pass

    monkeypatch.setattr(dataset, "HTTPSConnection", Connection)
    monkeypatch.setattr(dataset.time, "sleep", lambda _: None)
    return calls


def export(url=_URL):
    return Response(200, json.dumps({"export": {"link": url}}).encode())


def test_fetch_polls_then_downloads_zip_without_extracting(tmp_path, monkeypatch):
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr("train/_annotations.coco.json", "{}")
        archive.writestr("untrusted.py", "raise RuntimeError")
    calls = mock_requests(
        monkeypatch,
        Response(202),
        Response(200, b'{"ready":false}'),
        export(),
        Response(302, location="https://storage.googleapis.com/bucket/file"),
        Response(200, data.getvalue()),
    )
    path = tmp_path / "washing.zip"
    assert dataset.fetch(_SECRET, path) == path
    assert path.read_bytes() == data.getvalue()
    assert list(tmp_path.iterdir()) == [path]
    assert len(calls) == 5
    for host, method, url, headers in calls[:3]:
        assert (host, method, url) == (
            "api.roboflow.com",
            "GET",
            "/ric-development/washingsymbols-7l6gp/1/coco",
        )
        assert headers["Authorization"] == f"Bearer {_SECRET}"
    assert _SECRET not in str(calls[3:])
    assert all("Authorization" not in call[-1] for call in calls[3:])


@pytest.mark.parametrize(
    "responses",
    [
        [Response(401, _SECRET.encode())],
        [Response(302, location=_URL)],
        [export(), Response(302, location="http://storage.googleapis.com/file")],
        [export(), Response(200, b"not a ZIP")],
        [export(), OSError(f"server returned {_SECRET} at {_URL}")],
        [export(_URL + _SECRET)],
        [export("https://app.roboflow.com@example.org/")],
    ],
)
def test_failures_redacted_and_no_partial_file(responses, monkeypatch, tmp_path, capsys):
    calls = mock_requests(monkeypatch, *responses)
    path = tmp_path / "data.zip"
    with pytest.raises(dataset.FetchError) as caught:
        dataset.fetch(_SECRET, path)
    assert len(calls) == len(responses)
    assert not path.exists()
    printed = str(capsys.readouterr()) + "".join(traceback.format_exception(caught.value))
    assert _SECRET not in printed and "signed-url-secret" not in printed


def test_no_overwrite(tmp_path, monkeypatch):
    calls = mock_requests(monkeypatch)
    path = tmp_path / "data.zip"
    path.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        dataset.fetch(_SECRET, path)
    assert path.read_bytes() == b"existing"
    assert not calls


def test_other_versions_and_unsafe_slugs(tmp_path, monkeypatch):
    calls = mock_requests(monkeypatch, Response(404))
    with pytest.raises(dataset.FetchError, match="HTTP 404"):
        dataset.fetch(_SECRET, tmp_path / "a.zip", "laundrymate", "washingsymbols", 6)
    assert calls[0][2] == "/laundrymate/washingsymbols/6/coco"
    for workspace, project, version in [
        ("evil.com/", "x", 1),
        ("Ric", "x", 1),
        ("a", "b/../c", 1),
        ("a", "b", 0),
        ("a", "b", "1"),
        ("a", "b", True),
    ]:
        with pytest.raises(dataset.FetchError):
            dataset.fetch(_SECRET, tmp_path / "b.zip", workspace, project, version)
    assert len(calls) == 1
