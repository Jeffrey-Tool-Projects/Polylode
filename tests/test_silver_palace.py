import json
import struct

import numpy as np
import pytest

from polylode.extractor.settings import Settings
from polylode.extractor.sources import ExtractorError, registry
from test_interchange_glb import _scene, _read


def install(tmp_path):
    root = tmp_path / "Silver Palace" / "SilverPalace"
    (root / "Content/Paks").mkdir(parents=True)
    patch = root / "Saved/PersistentDownloadDir/Paks/DLC"
    patch.mkdir(parents=True)
    for name in ("ArtResCharResHero", "ShaderBytecode", "ArtResCharResNPC"):
        header = bytearray(144)
        header[:16] = b"-==--==--==--==-"
        header[16] = 7
        struct.pack_into("<II", header, 20, 144, 3)
        header[80] = 11
        records = b"".join(struct.pack("<QHBB", 1 if kind != 6 else 2, 0, 0, kind) for kind in (1, 2, 6))
        (patch / f"pakchunk19F-{name}-WindowsClient.utoc").write_bytes(header + records)
    return Settings(installs={"silver_palace": str(tmp_path)}, export_shaders=True)


def test_install_only_counts_containers_not_characters(tmp_path):
    logs = []
    source = registry()["silver_palace"]
    assert source.scan(install(tmp_path), logs.append) == []
    assert any("Hero=1" in line and "Shader=1" in line and "encrypted=2" in line for line in logs)


def test_update_and_bulk_entries_do_not_inflate_package_count(tmp_path):
    from polylode.extractor.silver_palace_source import inventory

    install(tmp_path)
    root = tmp_path / "Silver Palace"
    toc = next(root.rglob("*Hero*.utoc"))
    toc.with_name("pakchunk19F-ArtResCharResHero-WindowsClient_1_P.utoc").write_bytes(toc.read_bytes())
    counts = inventory(root)
    assert counts["Hero"] == 2
    assert counts["HeroPackages"] == 1
    assert counts["CharacterPackages"] == 1


def test_export_rig_and_shader_bundle(tmp_path):
    settings = install(tmp_path)
    folder = tmp_path / "source" / "Rig01"
    folder.mkdir(parents=True)
    settings.tools["silver_palace_scenes"] = str(folder.parent)
    document, arrays = _scene(folder)
    np.savez(folder / "x.npz", **arrays)
    scene = folder / "scene.json"
    scene.write_text(json.dumps(document), encoding="utf8")
    source = registry()["silver_palace"]
    model, = source.scan(settings, print)
    out = tmp_path / "out"
    out.mkdir()
    source.export(model, settings, out, ["glb", "fbx"], print)
    gltf, _, _ = _read(out / "Rig01.glb")
    assert len(gltf["skins"][0]["joints"]) == 2
    assert gltf["meshes"][0]["primitives"][0]["targets"]
    assert (out / "Rig01.fbx").stat().st_size
    data = json.loads((out / "Rig01.islandlife.json").read_bytes())
    assert data["identity"]["game"] == "silver_palace"
    assert data["materials"]["skin"]["native"]["floats"]["_Cutoff"] == .5
    assert json.loads((out / "Rig01.shaders/materials.json").read_bytes())["materials"]
    document["arrays"] = "../escape.npz"
    scene.write_text(json.dumps(document), encoding="utf8")
    with pytest.raises(ExtractorError):
        source.export(model, settings, out, ["glb"], print)
