import json
import sys
from types import SimpleNamespace

import pytest

import build


def test_incremental_release_stops_before_reusing_private_files(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(build, "FINAL", tmp_path)
    monkeypatch.setattr(sys, "argv", ["build.py", "--check-only"])
    leftover = tmp_path / "silver_palace_keys.json"
    leftover.write_text("{}")
    with pytest.raises(SystemExit, match="Private file in package"):
        build.main()
    assert leftover.read_text() == "{}"


def test_optional_silver_keys_only_allow_exact_copy_at_package_root(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "ROOT", tmp_path)
    source = tmp_path / build.SILVER_KEYS
    assert build.silver_keys_source() is None
    source.write_text("{}")
    with pytest.raises(SystemExit, match="Invalid Silver Palace"):
        build.silver_keys_source()
    source.write_text(json.dumps({"mainKey": "11" * 32}))
    assert build.silver_keys_source() == source
    target = tmp_path / "dist"
    target.mkdir()
    packaged = target / build.SILVER_KEYS
    packaged.write_bytes(source.read_bytes())
    build.check_private_files(target, source)
    with pytest.raises(SystemExit, match="Private file"):
        build.check_private_files(target)
    packaged.write_text(json.dumps({"mainKey": "22" * 32}))
    with pytest.raises(SystemExit, match="Private file"):
        build.check_private_files(target, source)
    packaged.write_bytes(source.read_bytes())
    nested = target / "tools"
    nested.mkdir()
    (nested / build.SILVER_KEYS).write_bytes(source.read_bytes())
    with pytest.raises(SystemExit, match="Private file"):
        build.check_private_files(target, source)


def test_packaged_selftest_must_detect_expected_silver_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(build, "FINAL", tmp_path / "dist")
    build.FINAL.mkdir()
    report = {"ok": True, "silver_palace_keys": False}

    def run(command, check):
        (build.FINAL / "selftest.json").write_text(json.dumps(report))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(build.subprocess, "run", run)
    assert build.selftest()
    (tmp_path / build.SILVER_KEYS).write_text(json.dumps({"mainKey": "11" * 32}))
    assert not build.selftest()
    report["silver_palace_keys"] = True
    assert build.selftest()


def test_source_copy_leaves_local_keys_outside_distribution(tmp_path, monkeypatch):
    from polylode.extractor import blender_files

    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(blender_files, "REQUIRED", [])
    local = tmp_path / ".local" / "keys"
    package = tmp_path / "polylode"
    local.mkdir(parents=True)
    package.mkdir()
    (local / "silver_palace_keys.json").write_text("{}")
    (local / "wuwa_aes_key.json").write_text("{}")
    (package / "wuwa_keys.json").write_text("{}")
    (package / "source_dependencies.json").write_text("{}")
    target = tmp_path / "dist"
    assert build.copy_sources(target) == 1
    assert (target / "polylode/source_dependencies.json").exists()
    build.check_private_files(target)


@pytest.mark.parametrize("name", ["keys.json", "silver_palace_keys.json", "WUWA_KEYS.JSON", "wuwa_aes_key.json"])
def test_release_refuses_leftover_key_files(tmp_path, name):
    nested = tmp_path / "tools" / "WuwaReader"
    nested.mkdir(parents=True)
    (nested / "CNKeys.json").write_text("{}")
    build.check_private_files(tmp_path)
    (nested / name).write_text("{}")
    with pytest.raises(SystemExit):
        build.check_private_files(tmp_path)


def test_copy_reader_skips_keys_but_keeps_runtime_data(tmp_path):
    source = tmp_path / "reader"
    source.mkdir()
    for name in ("wuwa.exe", "CUE4Parse-LICENSE", "wuwa.runtimeconfig.json", "wuwa_aes_key.json"):
        (source / name).write_text("{}")
    target = tmp_path / "dist"
    assert build.copy_wuwa_reader(target, source) == 3
    assert (target / "tools/WuwaReader/wuwa.runtimeconfig.json").exists()
    build.check_private_files(target)
