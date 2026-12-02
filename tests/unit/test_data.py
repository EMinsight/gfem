"""`gfem.data.fetch`: the documentation's files by name, with no network."""

import email.message
import io
import pathlib
import urllib.error
import warnings

import docs_pages as dp
import pytest

import gfem
from gfem import data


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _outside_a_checkout(monkeypatch):
    monkeypatch.setattr(data, "_checkout", lambda _repo_path: None)


def _urlopen(monkeypatch, served: dict[str, bytes]):
    """Serve ``served`` (URL -> bytes) in place of the network; a miss is a 404."""
    asked = []

    def urlopen(url, **_options):
        asked.append(url)
        if url not in served:
            raise urllib.error.HTTPError(
                url, 404, "Not Found", email.message.Message(), None
            )
        return _Response(served[url])

    monkeypatch.setattr(data.urllib.request, "urlopen", urlopen)
    return asked


def _url(ref, name):
    return f"https://raw.githubusercontent.com/benvial/gfem/{ref}/{data._FILES[name]}"


def test_an_unknown_name_lists_the_known_ones(tmp_path):
    with pytest.raises(ValueError, match=r"line\.msh") as error:
        data.fetch("nothing.msh", tmp_path)
    assert "strip_section.py" in str(error.value)
    assert not list(tmp_path.iterdir())


def test_every_registry_path_is_in_the_repository():
    missing = [name for name in data._FILES if not dp.repo_file(name).is_file()]
    assert not missing


def test_a_source_checkout_copies_its_own_file(tmp_path, monkeypatch):
    def refuse(*_arguments, **_options):
        raise AssertionError("a source checkout must not use the network")

    monkeypatch.setattr(data.urllib.request, "urlopen", refuse)
    path = data.fetch("line.msh", tmp_path)
    assert path == tmp_path / "line.msh"
    assert path.read_bytes() == dp.repo_file("line.msh").read_bytes()


def test_the_default_directory_is_the_current_one(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert data.fetch("line.msh") == pathlib.Path("line.msh")
    assert (tmp_path / "line.msh").is_file()


def test_the_directory_is_created(tmp_path):
    path = data.fetch("line.msh", tmp_path / "a" / "b")
    assert path.is_file()


def test_an_existing_file_is_returned_untouched(tmp_path, monkeypatch):
    (tmp_path / "line.msh").write_bytes(b"mine")
    _outside_a_checkout(monkeypatch)
    asked = _urlopen(monkeypatch, {})
    assert data.fetch("line.msh", tmp_path).read_bytes() == b"mine"
    assert not asked


def test_a_release_downloads_the_tag_named_after_its_version(tmp_path, monkeypatch):
    _outside_a_checkout(monkeypatch)
    monkeypatch.setattr(gfem, "__version__", "0.2.0")
    asked = _urlopen(monkeypatch, {_url("0.2.0", "line.msh"): b"mesh"})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        path = data.fetch("line.msh", tmp_path)
    assert path.read_bytes() == b"mesh"
    assert asked == [_url("0.2.0", "line.msh")]


def test_a_file_newer_than_the_release_comes_from_main_with_a_warning(
    tmp_path, monkeypatch
):
    _outside_a_checkout(monkeypatch)
    monkeypatch.setattr(gfem, "__version__", "0.2.0")
    asked = _urlopen(monkeypatch, {_url("main", "line.msh"): b"newer"})
    with pytest.warns(UserWarning, match=r"0\.2\.0.*main"):
        path = data.fetch("line.msh", tmp_path)
    assert path.read_bytes() == b"newer"
    assert asked == [_url("0.2.0", "line.msh"), _url("main", "line.msh")]


@pytest.mark.parametrize("version", ["0.3.0.dev4", "0.2.0+g1a2b3c", "0.3.dev0+gabc"])
def test_a_development_version_reads_main_directly(tmp_path, monkeypatch, version):
    _outside_a_checkout(monkeypatch)
    monkeypatch.setattr(gfem, "__version__", version)
    asked = _urlopen(monkeypatch, {_url("main", "line.msh"): b"dev"})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        path = data.fetch("line.msh", tmp_path)
    assert path.read_bytes() == b"dev"
    assert asked == [_url("main", "line.msh")]


def test_another_http_error_is_not_swallowed(tmp_path, monkeypatch):
    _outside_a_checkout(monkeypatch)
    monkeypatch.setattr(gfem, "__version__", "0.2.0")

    def urlopen(url, **_options):
        raise urllib.error.HTTPError(url, 500, "Boom", email.message.Message(), None)

    monkeypatch.setattr(data.urllib.request, "urlopen", urlopen)
    with pytest.raises(urllib.error.HTTPError):
        data.fetch("line.msh", tmp_path)
    assert not list(tmp_path.iterdir())


def test_an_interrupted_download_leaves_no_file(tmp_path, monkeypatch):
    _outside_a_checkout(monkeypatch)
    monkeypatch.setattr(gfem, "__version__", "0.2.0")

    class Cut(_Response):
        def read(self, *_arguments):
            raise ConnectionResetError("cut")

    monkeypatch.setattr(
        data.urllib.request, "urlopen", lambda _url, **_options: Cut(b"x")
    )
    with pytest.raises(ConnectionResetError):
        data.fetch("line.msh", tmp_path)
    assert not list(tmp_path.iterdir())


def test_a_failed_write_leaves_no_half_file(tmp_path, monkeypatch):
    def replace(_self, _target):
        raise OSError("rename failed")

    monkeypatch.setattr(data.pathlib.Path, "replace", replace)
    with pytest.raises(OSError, match="rename failed"):
        data.fetch("line.msh", tmp_path)
    assert not list(tmp_path.iterdir())
