"""LiBan: the Metal CPU emulation's compiled-kernel cache is private (#12).

The emulation compiles the .metal source to a shared object and loads it
with ctypes, under a name anyone can compute from the public source. The
cache directory must therefore be the user's own (not a shared, predictable
path in the temp directory) and both it and the library are refused when a
symlink, another user's, or writable by others.
"""
import os
import shutil
import stat
import sys

import pytest

from liban import _metal

POSIX = hasattr(os, "getuid")


def _symlink(src, dst):
    try:
        os.symlink(src, dst, target_is_directory=os.path.isdir(src))
    except (OSError, NotImplementedError) as e:
        pytest.skip(f"symlinks not available here: {e}")


def test_default_cache_is_per_user(monkeypatch, tmp_path):
    monkeypatch.delenv(_metal.EMU_CACHE_ENV, raising=False)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("TEMP", str(tmp_path))
    monkeypatch.setenv("TMP", str(tmp_path))
    import tempfile
    monkeypatch.setattr(tempfile, "tempdir", None)        # re-read the environment
    path = _metal.emu_cache_dir()
    name = os.path.basename(path)
    assert os.path.dirname(path) == str(tmp_path)
    assert name != "liban_metal_emu" and name.startswith("liban_metal_emu-")
    assert os.path.isdir(path)
    if POSIX:
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o700


def test_env_names_the_cache(monkeypatch, tmp_path):
    want = tmp_path / "kernels"
    monkeypatch.setenv(_metal.EMU_CACHE_ENV, str(want))
    assert _metal.emu_cache_dir() == str(want)
    assert want.is_dir()


def test_symlinked_cache_is_refused(monkeypatch, tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    _symlink(str(real), str(link))
    monkeypatch.setenv(_metal.EMU_CACHE_ENV, str(link))
    with pytest.raises(RuntimeError, match="symlink"):
        _metal.emu_cache_dir()


def test_cache_path_that_is_a_file_is_refused(monkeypatch, tmp_path):
    f = tmp_path / "notadir"
    f.write_text("x")
    monkeypatch.setenv(_metal.EMU_CACHE_ENV, str(f))
    with pytest.raises((RuntimeError, OSError)):
        _metal.emu_cache_dir()


@pytest.mark.skipif(not POSIX, reason="file modes are POSIX")
def test_cache_writable_by_others_is_refused(monkeypatch, tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir()
    os.chmod(shared, 0o777)
    monkeypatch.setenv(_metal.EMU_CACHE_ENV, str(shared))
    with pytest.raises(RuntimeError, match="writable by group or others"):
        _metal.emu_cache_dir()
    os.chmod(shared, 0o700)
    assert _metal.emu_cache_dir() == str(shared)


def test_planted_library_symlink_is_refused(tmp_path):
    real = tmp_path / "evil.so"
    real.write_bytes(b"\0")
    link = tmp_path / "anuga_de_0123456789abcdef.so"
    _symlink(str(real), str(link))
    with pytest.raises(RuntimeError, match="symlink"):
        _metal._require_private(str(link), directory=False)
    _metal._require_private(str(real), directory=False)   # a plain file of ours is fine


def test_compiled_library_is_private_under_a_group_writable_umask(monkeypatch, tmp_path):
    """The compiler creates its output 0777 & ~umask; with umask 0002 (the
    default for ordinary users on Ubuntu and Fedora desktops) the library
    came out 0775 and the ownership check refused it on every run. The
    runtime must make the library its own before it takes the cached name."""
    import ctypes
    import subprocess
    cache = tmp_path / "emu"
    monkeypatch.setenv(_metal.EMU_CACHE_ENV, str(cache))
    monkeypatch.setattr(_metal, "_read_source", lambda: "// kernels")
    compiled = []

    def fake_compiler(cmd, check):
        out = cmd[cmd.index("-o") + 1]
        with open(out, "wb") as f:
            f.write(b"\0")
        if POSIX:
            os.chmod(out, 0o775)               # 0777 & ~0002: a compiler's output under that umask
        compiled.append(out)

    monkeypatch.setattr(subprocess, "run", fake_compiler)
    monkeypatch.setattr(ctypes, "CDLL", lambda path: path)
    old = os.umask(0o002)
    try:
        rt = _metal._EmuRuntime()
    finally:
        os.umask(old)
    assert len(compiled) == 1
    so = rt.lib
    assert os.path.dirname(so) == str(cache) and os.path.isfile(so)
    assert not os.path.exists(compiled[0])     # the temporary name was renamed
    if POSIX:
        assert stat.S_IMODE(os.stat(so).st_mode) == 0o700
    _metal._require_private(so, directory=False)
    # A second runtime loads the cached library without recompiling.
    _metal._EmuRuntime()
    assert len(compiled) == 1


@pytest.mark.skipif(sys.platform == "darwin" and _metal.metal_available(), reason="real Metal here")
def test_emulation_compiles_into_the_private_cache(monkeypatch, tmp_path):
    if not (shutil.which(os.environ.get("CXX", "c++")) or shutil.which("c++")):
        pytest.skip("no C++ compiler for the emulation")
    cache = tmp_path / "emu"
    monkeypatch.setenv(_metal.EMU_CACHE_ENV, str(cache))
    rt = _metal._EmuRuntime()
    built = [p for p in os.listdir(cache) if p.startswith("anuga_de_") and p.endswith(".so")]
    assert len(built) == 1, os.listdir(cache)
    assert rt.lib is not None
    # A second runtime reuses the compiled library instead of rebuilding it.
    mtime = os.stat(cache / built[0]).st_mtime_ns
    _metal._EmuRuntime()
    assert os.stat(cache / built[0]).st_mtime_ns == mtime
