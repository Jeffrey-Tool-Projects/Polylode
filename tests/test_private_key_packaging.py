import sys

import pytest

import build


def test_incremental_release_stops_before_reusing_private_files(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "FINAL", tmp_path)
    monkeypatch.setattr(sys, "argv", ["build.py", "--check-only"])
    leftover = tmp_path / "silver_palace_keys.json"
    leftover.write_text("{}")
    with pytest.raises(SystemExit, match="Private file in package"):
        build.main()
    assert leftover.read_text() == "{}"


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
