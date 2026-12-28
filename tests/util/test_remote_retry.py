import io
import urllib.error

import numpy as np
import pytest

import pymoo.util.remote as remote
from pymoo.util.remote import Remote


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _server(tmp_path):
    return Remote("https://example.invalid/", str(tmp_path / "cache"))


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(remote.time, "sleep", lambda _: None)


def test_transient_errors_are_retried(tmp_path, monkeypatch):
    calls = []

    def urlopen(url, timeout=None):
        calls.append(url)
        if len(calls) < 3:
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, None)
        return _Response(b"1.0 2.0\n3.0 4.0\n")

    monkeypatch.setattr(remote.urllib.request, "urlopen", urlopen)

    data = _server(tmp_path).load("pf", "a.pf")

    np.testing.assert_allclose(data, [[1.0, 2.0], [3.0, 4.0]])
    assert len(calls) == 3


def test_missing_file_is_not_retried(tmp_path, monkeypatch):
    calls = []

    def urlopen(url, timeout=None):
        calls.append(url)
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(remote.urllib.request, "urlopen", urlopen)

    with pytest.raises(OSError, match="could not download"):
        _server(tmp_path).load("pf", "missing.pf")

    assert len(calls) == 1


def test_gives_up_after_all_attempts(tmp_path, monkeypatch):
    calls = []

    def urlopen(url, timeout=None):
        calls.append(url)
        raise urllib.error.URLError("network down")

    monkeypatch.setattr(remote.urllib.request, "urlopen", urlopen)

    with pytest.raises(OSError, match="could not download"):
        _server(tmp_path).load("pf", "a.pf")

    assert len(calls) == remote.DOWNLOAD_ATTEMPTS
