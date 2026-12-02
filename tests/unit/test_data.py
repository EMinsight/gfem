"""`gfem.data.fetch`: the documentation's files by name, with no network."""

import email.message
import io
import os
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


#: The module's own checkout lookup (the unit conftest maps it to the repository).
CHECKOUT = data._checkout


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
    with pytest.raises(OSError, match=r"line\.msh.*HTTP 500.*by hand") as error:
        data.fetch("line.msh", tmp_path)
    assert str(tmp_path) in str(error.value)
    assert _url("0.2.0", "line.msh") in str(error.value)
    assert isinstance(error.value.__cause__, urllib.error.HTTPError)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("version", ["0.2.0", "0.3.dev1"])
def test_an_unreachable_network_names_the_file_the_url_and_the_directory(
    tmp_path, monkeypatch, version
):
    _outside_a_checkout(monkeypatch)
    monkeypatch.setattr(gfem, "__version__", version)

    def urlopen(_url, **_options):
        raise urllib.error.URLError("Name or service not known")

    monkeypatch.setattr(data.urllib.request, "urlopen", urlopen)
    with pytest.raises(
        OSError, match=r"line\.msh.*raw\.githubusercontent.*by hand"
    ) as e:
        data.fetch("line.msh", tmp_path)
    assert "Name or service not known" in str(e.value)
    assert str(tmp_path) in str(e.value)
    assert isinstance(e.value.__cause__, urllib.error.URLError)
    assert not list(tmp_path.iterdir())


def test_a_file_missing_on_main_too_is_an_error_naming_it(tmp_path, monkeypatch):
    _outside_a_checkout(monkeypatch)
    monkeypatch.setattr(gfem, "__version__", "0.2.0")
    _urlopen(monkeypatch, {})  # every URL is a 404
    with (
        pytest.warns(UserWarning, match="main"),
        pytest.raises(OSError, match=r"line\.msh.*by hand"),
    ):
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


def test_a_fetched_file_follows_the_umask(tmp_path):
    import stat

    if os.name == "nt":
        pytest.skip("POSIX permission bits")
    old = os.umask(0o027)
    try:
        path = data.fetch("line.msh", tmp_path)
    finally:
        os.umask(old)
    assert stat.S_IMODE(path.stat().st_mode) == 0o666 & ~0o027


def test_the_source_checkout_is_the_root_of_a_src_layout(tmp_path):
    root = tmp_path / "repo"
    module = root / "src" / "gfem" / "data.py"
    module.parent.mkdir(parents=True)
    (root / "docs").mkdir()
    (root / "docs" / "x.msh").write_text("x", encoding="utf-8")
    # No pyproject.toml: not a checkout, even though docs/x.msh exists.
    assert data._checkout_in(module, "docs/x.msh") is None
    (root / "pyproject.toml").write_text("", encoding="utf-8")
    assert data._checkout_in(module, "docs/x.msh") == root / "docs" / "x.msh"
    assert data._checkout_in(module, "docs/other.msh") is None


def test_an_installed_layout_is_not_a_checkout(tmp_path):
    # site-packages/gfem/data.py with a stray docs folder and pyproject two
    # levels up: parents[1] is "site-packages", not "src".
    module = tmp_path / "lib" / "site-packages" / "gfem" / "data.py"
    module.parent.mkdir(parents=True)
    (tmp_path / "lib" / "docs").mkdir()
    (tmp_path / "lib" / "docs" / "x.msh").write_text("x", encoding="utf-8")
    (tmp_path / "lib" / "pyproject.toml").write_text("", encoding="utf-8")
    assert data._checkout_in(module, "docs/x.msh") is None


def test_the_installed_module_outside_a_checkout_gives_none(tmp_path, monkeypatch):
    fake = tmp_path / "site-packages" / "gfem" / "data.py"
    fake.parent.mkdir(parents=True)
    monkeypatch.setattr(data, "__file__", str(fake))
    assert CHECKOUT("docs/tutorials/data/line.msh") is None
