import json

import pytest

from polylode.gf2 import bundles


def test_a_bundle_the_install_no_longer_has_leaves_the_index(tmp_path, monkeypatch):
    install = tmp_path / "install"
    folder = install / "GF2_Exilium_Data" / "LocalCache" / "Data" / "AssetBundles_Windows"
    folder.mkdir(parents=True)
    kept = folder / "kept.bundle"
    kept.write_bytes(b"x")
    stat = kept.stat()
    relative = "GF2_Exilium_Data/LocalCache/Data/AssetBundles_Windows/"
    index = tmp_path / "bundle_index.jsonl"
    rows = [{"path": relative + "kept.bundle", "stamp": [stat.st_size, stat.st_mtime_ns], "members": []},
            {"path": relative + "renamed_away.bundle", "stamp": [1, 1], "members": [{"offset": 0, "cabs": [], "containers": []}]}]
    index.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    monkeypatch.setattr(bundles, "configure_unity", lambda _install: {"version": "2019.4.29f1", "source": "test"})
    monkeypatch.setattr(bundles, "index_row", lambda *a, **k: (_ for _ in ()).throw(AssertionError("nothing to read")))
    bundles.scan(install, index)
    left = [json.loads(line)["path"] for line in index.read_text(encoding="utf8").splitlines()]
    assert left == [relative + "kept.bundle"]


def _install(tmp_path, monkeypatch, count):
    folder = tmp_path / "install" / "GF2_Exilium_Data" / "LocalCache" / "Data" / "AssetBundles_Windows"
    folder.mkdir(parents=True)
    for number in range(count):
        (folder / f"{number:03}.bundle").write_bytes(b"x")
    monkeypatch.setattr(bundles, "configure_unity", lambda _install: {"version": "2019.4.29f1", "source": "test"})
    read = []

    def index_row(path, relative, stamp, cache):
        read.append(relative)
        return {"path": relative, "stamp": stamp, "members": []}

    monkeypatch.setattr(bundles, "index_row", index_row)
    return tmp_path / "install", tmp_path / "bundle_index.jsonl", read


def test_a_parallel_scan_stopped_part_way_goes_on_from_what_its_workers_had_read(tmp_path, monkeypatch):
    from polylode.core import parallel as sharing
    from polylode.extractor import gf2_source, jobs
    install, index, read = _install(tmp_path, monkeypatch, 5)
    monkeypatch.setattr(bundles, "PARALLEL_FROM", 2)
    monkeypatch.setattr(sharing, "worker_count", lambda *_: 3)       # whatever the machine has

    def stopped(_kind, tasks, _log):
        for task in tasks[:3]:
            gf2_source.index_rows({**task, "paths": task["paths"][:1]})
        with open(tasks[0]["rows"], "a", encoding="utf8") as rows:
            rows.write('{"path": "GF2_Exi')                      # the row it was writing when it was ended
        raise KeyboardInterrupt

    monkeypatch.setattr(jobs, "in_workers", stopped)
    parallel = lambda relatives: gf2_source._index_in_workers(install, tmp_path, relatives, lambda _line: None)
    with pytest.raises(KeyboardInterrupt):
        bundles.scan(install, index, parallel=parallel)
    first = list(read)
    assert len(first) == 3
    read.clear()
    monkeypatch.setattr(jobs, "in_workers", lambda _kind, tasks, _log: [gf2_source.index_rows(task) for task in tasks])
    bundles.scan(install, index, parallel=parallel)
    assert len(read) == 2 and not set(read) & set(first)         # only what was missing
    rows = [json.loads(line)["path"] for line in index.read_text(encoding="utf8").splitlines()]
    assert sorted(rows) == sorted(first + read)
    assert not list(tmp_path.glob("bundle_index.worker-*"))


def test_an_index_ending_in_half_a_line_is_mended(tmp_path, monkeypatch):
    install, index, read = _install(tmp_path, monkeypatch, 2)
    bundles.scan(install, index)
    whole = index.read_bytes()
    index.write_bytes(whole[:-9])
    read.clear()
    bundles.scan(install, index)
    assert len(read) == 1
    assert len([json.loads(line) for line in index.read_text(encoding="utf8").splitlines()]) == 2
