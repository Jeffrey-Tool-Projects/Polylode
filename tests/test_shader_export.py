import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from polylode.extractor import shader_export
from polylode.extractor.gltf_runtime import read
from polylode.interchange import glb


def fixture(tmp_path, family="endfield"):
    from test_interchange_glb import _scene
    document, arrays = _scene(tmp_path)
    for material in document["materials"].values():
        if family == "silver_palace":
            material["source_package"] = "SilverPalace/Content/Test"
            material["native_material"] = {"Scalars": {"Shadow Intensity": .37}}
        elif family == "wuwa":
            material["native_material"] = {"Scalars": {"ShadowProcess": .37}}
        else:
            material["shader"] = "HGRP/CharacterNPR" if family == "endfield" else "gf_shader/pbr/character/uber"
    path = tmp_path / "model.glb"
    glb.write(document, arrays, tmp_path, path)
    return path


def test_silver_normal_reaches_the_packed_shader_output(tmp_path):
    from PIL import Image
    from test_interchange_glb import _scene
    blender = os.environ.get("BLENDER_EXE") or shutil.which("blender")
    if not blender:
        pytest.skip("Blender required for material readback")
    doc, arrays = _scene(tmp_path)
    arrays["p0_wgt"][-1] = [1, 0]
    mat = doc["materials"]["skin"]
    mat["source_package"] = "SilverPalace/Content/Test"
    mat["native_material"] = {"Scalars": {"Shadow Intensity": .37}}
    Image.new("RGB", (4, 4), (150, 90, 247)).save(tmp_path / "n.png")
    mat["maps"]["NormalMap"] = dict(file="n.png", srgb=False, normal_map=True)
    source = tmp_path / "model.glb"
    glb.write(doc, arrays, tmp_path, source)
    bundle = shader_export.write_bundle(source, tmp_path / "test.shaders")
    output = tmp_path / "test.blend"
    shader_export.write_blend(bundle, Path(blender), output)
    check = tmp_path / "read.py"
    check.write_text("""
import bpy
tree = bpy.data.materials["skin"].node_tree
todo = [n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output]
seen = set()
while todo:
    node = todo.pop()
    if node in seen:
        continue
    seen.add(node)
    todo.extend(link.from_node for s in node.inputs for link in s.links)
normal, = [n for n in seen if n.type == "NORMAL_MAP"]
assert normal.space == "TANGENT"
image = normal.inputs['Color'].links[0].from_node.image
assert image.packed_file and image.colorspace_settings.name == 'Non-Color'
""", encoding="utf8")
    subprocess.run([blender, "--background", str(output), "--python-exit-code", "1", "--python", str(check)],
                   check=True, timeout=180)


def test_legacy_silver_surface_requires_matching_local_material_and_texture(tmp_path, monkeypatch):
    import hashlib
    from polylode.core import paths
    from polylode.extractor.character_styles import cached_silver_surface

    monkeypatch.setattr(paths, "derived_root", lambda: tmp_path)
    cache = tmp_path / "assets_cache"
    case = cache / "silver_palace/cases/Test"
    case.mkdir(parents=True)
    surface = cache / "silver_palace/source/map.png"
    surface.parent.mkdir()
    surface.write_bytes(b"test texture")
    info = {"file": "../../source/map.png", "sha256": hashlib.sha256(surface.read_bytes()).hexdigest()}
    material = {"source_json_sha256": "a"*64, "maps": {"MRA Map": info}}
    (case / "source_document.json").write_text(json.dumps({"materials": {"slot": material}}))
    path = cache / "extractor/preview/v15/silver_palace/Test/Test.glb"
    lookup = cached_silver_surface(path)
    assert lookup("slot", material) == surface.resolve().as_uri()
    assert not lookup("slot", dict(material, source_json_sha256="b"*64))
    assert not cached_silver_surface(tmp_path / "Test.glb")("slot", material)
    surface.write_bytes(b"stale")
    assert not cached_silver_surface(path)("slot", material)


def test_silver_material_recognition_and_effect_coverage():
    from polylode.extractor.character_styles import native_style

    record = {"source_package": "SilverPalace/Content/Test", "native_material": {"BlendMode": 2},
              "base": "T_BaseMap_White", "profile": "base_texture_inferred",
              "maps": {"FireTex": {}, "FireStrength": {}, "T_BaseMap_White": {}}}
    style = native_style(record)
    assert style["family"] == "silver_palace" and style["missingEffectCoverage"]
    assert not native_style(dict(record, base="BaseMap"))["missingEffectCoverage"]
    assert not native_style(dict(record, maps={"T_BaseMap_White": {}}))["missingEffectCoverage"]
    assert native_style(dict(record, source_package="Wuthering/Content/Test"))["family"] == "wuwa"
    assert not native_style(dict(record, source_package="Wuthering/Content/Test")).get("missingEffectCoverage")


def test_local_silver_scene_uses_configured_blender(tmp_path, monkeypatch):
    from polylode.extractor import silver_palace_source as source
    from polylode.extractor.sources import Model
    from polylode.extractor.settings import Settings
    blender = tmp_path / "blender.exe"
    blender.touch()
    settings = Settings(tools={"silver_palace_scenes": str(tmp_path), "blender": str(blender)})
    model = Model("silver_palace", "Rig", "Rig", detail={"sha256": "test"})
    monkeypatch.setattr(source, "_scene", lambda *_: (tmp_path / "scene.json", {"name": "Rig"}, "test"))
    monkeypatch.setattr(source, "write_own", lambda *args, **kwargs: (args[4], kwargs["export_shaders"]))
    assert source.SilverPalaceSource().export(model, settings, tmp_path, ["glb"], print) == (blender, True)


def test_silver_shader_bundle_keeps_mra_and_hides_only_unmapped_effect(tmp_path):
    from test_interchange_glb import _scene
    document, arrays = _scene(tmp_path)
    first, second = document["materials"].values()
    for record in (first, second):
        record["source_package"] = "SilverPalace/Content/Test"
        record["native_material"] = {"BlendMode": 1, "Scalars": {"Shadow Intensity": .37}}
        record["cutoff"] = .33
    first["maps"]["MRA Map"] = dict(next(iter(first["maps"].values())), srgb=False)
    second.update(base="T_BaseMap_White", profile="base_texture_inferred")
    second["maps"] = {k: dict(first["maps"]["MRA Map"]) for k in ("T_BaseMap_White", "Central Tex", "SwirlMap")}
    model = tmp_path / "material.glb"
    glb.write(document, arrays, tmp_path, model)
    data, _ = read(model)
    assert data["materials"][0]["alphaMode"] == "MASK"
    assert data["materials"][1]["alphaMode"] == "BLEND"
    assert data["materials"][1]["pbrMetallicRoughness"]["baseColorFactor"][3] == 0
    bundle = shader_export.write_bundle(model, tmp_path / "shader")
    body, effect = json.loads((bundle / "materials.json").read_text(encoding="utf-8"))["materials"]
    assert body["family"] == "silver_palace" and body["silverShadow"] == .37
    assert (bundle / body["surface"]).is_file()
    assert effect["missingEffectCoverage"]


def test_bundle_is_self_contained_and_materials_have_stable_ids(tmp_path):
    source = fixture(tmp_path)
    bundle = shader_export.write_bundle(source, tmp_path / "model.shaders")
    source.unlink()
    moved = tmp_path / "moved"
    bundle.rename(moved)
    document, _ = read(moved / "model.glb")
    manifest = json.loads((moved / "materials.json").read_text(encoding="utf-8"))
    assert [m["extras"]["polylode_material_index"] for m in document["materials"]] == [0, 1]
    assert {m["id"] for m in manifest["materials"]} == {0, 1}
    assert {b["material"] for b in manifest["bindings"]} == {0, 1}
    assert str(tmp_path) not in json.dumps(manifest)
    assert "file:" not in json.dumps(manifest)
    for material in manifest["materials"]:
        for key in ("baseTexture", "surface", "ramp", "shadowLut"):
            if material[key]:
                assert not Path(material[key]).is_absolute()
                assert (moved / material[key]).is_file()
    assert "from polylode" not in (moved / "import_blender.py").read_text(encoding="utf-8")


def test_preview_never_builds_shader_companions_and_setting_roundtrips(tmp_path):
    from polylode.extractor.settings import Settings, load, save
    from polylode.extractor.preview import preview_settings
    assert not Settings().export_shaders                       # written only when the user ticks it
    settings = Settings(export_shaders=True, tools={"blender": "blender.exe"})
    assert not preview_settings(settings).export_shaders
    assert settings.export_shaders
    path = tmp_path / "settings.json"
    settings.export_shaders = False
    save(settings, path)
    assert not load(path).export_shaders


def test_shader_export_without_blender_returns_portable_bundle(tmp_path):
    from polylode.extractor.sources import write_own
    from test_interchange_glb import _scene
    import numpy as np
    document, arrays = _scene(tmp_path)
    document["materials"]["skin"]["shader"] = "HGRP/CharacterNPR"
    source = tmp_path / "scene.json"
    source.write_text(json.dumps(document), encoding="utf-8")
    np.savez(tmp_path / document["arrays"], **arrays)
    log = []
    output = tmp_path / "export"
    output.mkdir()
    files = write_own([], source, output, "character", None, log.append, export_shaders=True)
    assert output / "character.shaders" / "model.glb" in files
    assert output / "character.shaders" / "import_blender.py" in files
    assert not list(output.glob("*.shaded.blend"))
    assert any("未設定 Blender" in line for line in log)


@pytest.mark.parametrize("family", ["endfield", "gf2", "wuwa", "silver_palace"])
def test_relocated_bundle_builds_packed_blend_and_renders(tmp_path, family):
    blender = os.environ.get("BLENDER_EXE") or shutil.which("blender")
    if not blender:
        pytest.skip("BLENDER_EXE is needed for the real Blender shader check")
    source = fixture(tmp_path, family)
    bundle = shader_export.write_bundle(source, tmp_path / "model.shaders")
    moved = tmp_path / "relocated shaders"
    bundle.rename(moved)
    source.unlink()
    output = tmp_path / "character.shaded.blend"
    shader_export.write_blend(moved, Path(blender), output)
    check = tmp_path / "check.py"
    check.write_text('''
import bpy
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
assert set(bpy.context.scene["polylode_shader_materials"]) == {0, 1}
assert all(m.get("polylode_character_style") for m in bpy.data.materials)
assert all(i.packed_file for i in bpy.data.images if i.source == "FILE" and i.size[0])
scene = bpy.context.scene
bpy.context.view_layer.update()
depsgraph = bpy.context.evaluated_depsgraph_get()
for obj in scene.objects:
    if obj.type == "MESH":
        evaluated = obj.evaluated_get(depsgraph)
        for corner in evaluated.bound_box:
            projected = world_to_camera_view(scene, scene.camera, evaluated.matrix_world @ Vector(corner))
            assert 0 <= projected.x <= 1 and 0 <= projected.y <= 1, tuple(projected)
scene.render.engine = "BLENDER_EEVEE"
scene.render.resolution_x = 64
scene.render.resolution_y = 64
scene.render.resolution_percentage = 100
scene.render.filepath = str(Path(bpy.data.filepath).with_suffix(".png"))
bpy.ops.render.render(write_still=True)
assert Path(scene.render.filepath).stat().st_size > 200
''', encoding="utf-8")
    done = subprocess.run([blender, "--background", str(output), "--python-exit-code", "1", "--python", str(check)],
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
    assert done.returncode == 0, done.stdout + done.stderr
