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


def test_install_only_counts_containers_not_characters(tmp_path, monkeypatch):
    from polylode.extractor import silver_palace_source as sp

    monkeypatch.setattr(sp, "find_keys", lambda settings: None)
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


def test_silver_shader_choice_is_independent_and_never_applies_to_preview(tmp_path):
    from polylode.extractor.preview import preview_settings
    from polylode.extractor.settings import load, save
    settings = Settings()
    assert settings.silver_shaders and not settings.export_shaders
    assert not preview_settings(settings).silver_shaders
    assert settings.silver_shaders
    settings.silver_shaders = False
    settings.export_shaders = True
    save(settings, tmp_path / "settings.json")
    restored = load(tmp_path / "settings.json")
    assert not restored.silver_shaders and restored.export_shaders


def test_export_rig_and_shader_bundle(tmp_path):
    settings = install(tmp_path)
    settings.export_shaders = False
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
    maps = json.loads((out / "Rig01.shaders/texture_maps.json").read_bytes())["skin"]
    assert maps["_Normal"]["color_space"] == "linear"
    assert maps["_MainTex"]["file"] == maps["_Normal"]["file"]
    assert (out / "Rig01.shaders" / maps["_Normal"]["file"]).read_bytes() == (folder / "textures/base.png").read_bytes()
    glb_only = tmp_path / "glb_only"
    glb_only.mkdir()
    listed = source.export(model, settings, glb_only, ["glb"], print)
    assert glb_only / "Rig01.shaders/texture_maps.json" in listed
    assert glb_only / "Rig01.shaders" / maps["_Normal"]["file"] in listed
    settings.silver_shaders = False
    settings.export_shaders = True
    plain = tmp_path / "plain"
    plain.mkdir()
    source.export(model, settings, plain, ["glb"], print)
    assert (plain / "Rig01.glb").is_file()
    assert not (plain / "Rig01.shaders").exists()
    document["arrays"] = "../escape.npz"
    scene.write_text(json.dumps(document), encoding="utf8")
    with pytest.raises(ExtractorError):
        source.export(model, settings, out, ["glb"], print)


def test_keys_validation_and_usmap_detection(tmp_path):
    from polylode.silver_palace import extract

    bare = extract.keys_from_text("0x" + "ab" * 32)
    assert bare == {"mainKey": "0x" + "AB" * 32, "dynamicKeys": []}

    parsed = extract.keys_from_text(json.dumps({
        "dynamicKeys": [{"guid": "bfff2ac0-4626-241b-525f-44ae621d29e2", "key": "11" * 32}],
    }))
    assert parsed["mainKey"] == "0x" + "00" * 32
    assert parsed["dynamicKeys"] == [{"guid": "BFFF2AC04626241B525F44AE621D29E2", "key": "0x" + "11" * 32}]

    with pytest.raises(ValueError):
        extract.keys_from_text("not-hex")
    with pytest.raises(ValueError):
        extract.normalize_keys({
            "dynamicKeys": [
                {"guid": "11" * 16, "key": "aa" * 32},
                {"guid": "11" * 16, "key": "bb" * 32},
            ],
        })

    key_file = tmp_path / "silver_palace_keys.json"
    key_file.write_text(json.dumps(parsed), encoding="utf-8")
    assert extract.is_keys_file(key_file)

    usmap = tmp_path / "SilverPalace.usmap"
    usmap.write_bytes(b"\xc4\x30\x03\x00test")
    assert extract.is_usmap_file(usmap)
    bad = tmp_path / "bad.usmap"
    bad.write_bytes(b"NOPE")
    assert not extract.is_usmap_file(bad)


def test_find_keys_ignores_wuwa_key_files(tmp_path, monkeypatch):
    from polylode.extractor import silver_palace_source as sp

    monkeypatch.setattr(sp.bundled, "root", lambda: tmp_path)
    monkeypatch.setattr(sp, "_search_places", lambda _settings: [tmp_path])
    wuwa = tmp_path / "wuwa_aes_key.json"
    wuwa.write_text(json.dumps({"mainKey": "0x" + "11" * 32, "dynamicKeys": []}), encoding="utf-8")
    assert sp.find_keys(Settings()) is None

    mine = tmp_path / "silver_palace_keys.json"
    mine.write_text(json.dumps({"mainKey": "0x" + "22" * 32, "dynamicKeys": []}), encoding="utf-8")
    assert sp.find_keys(Settings()) == mine


def test_silver_keys_default_and_override(tmp_path, monkeypatch):
    from polylode.extractor import silver_palace_source as sp

    monkeypatch.setattr(sp.bundled, "root", lambda: tmp_path)
    monkeypatch.setattr(sp, "_search_places", lambda settings: [tmp_path])
    default = tmp_path / "silverpalace-keys.json"
    default.write_text(json.dumps({"mainKey": "11" * 32}))
    other = tmp_path / "silver-other.json"
    other.write_text(json.dumps({"mainKey": "22" * 32}))
    settings = install(tmp_path)
    source = registry()["silver_palace"]
    assert source.find_tool(sp.KEYS.key, settings) == default
    monkeypatch.setattr(sp, "_scan_archives", lambda settings, root, keys, log: [keys])
    assert source.scan(settings, print) == [default]
    settings.tools[sp.KEYS.key] = str(other)
    assert source.scan(settings, print) == [other]
    default.write_text("{}")
    assert sp.find_keys(Settings()) == other


def test_reader_command_and_candidate_filtering(tmp_path):
    from polylode.silver_palace import extract

    cmd = extract.command(tmp_path / "wuwa.exe", tmp_path / "dotnet", tmp_path / "game",
                          tmp_path / "keys.json", tmp_path / "out", "index", usmap=tmp_path / "m.usmap")
    assert cmd[:5] == [str(tmp_path / "wuwa.exe"), "--game", "silver_palace", "--usmap", str(tmp_path / "m.usmap")]

    dll_cmd = extract.command(tmp_path / "wuwa.dll", tmp_path / "dotnet", tmp_path / "game",
                              tmp_path / "keys.json", tmp_path / "out", "mesh", "Hero/SK_A.uasset")
    assert dll_cmd[:4] == [str(tmp_path / "dotnet" / "dotnet.exe"), str(tmp_path / "wuwa.dll"), "--game", "silver_palace"]
    assert dll_cmd[-2:] == ["mesh", "Hero/SK_A.uasset"]

    files = [
        "SilverPalace/Content/ArtRes/CharRes/Hero/Alice/Mesh/SK_Alice_Default.uasset",
        "SilverPalace/Content/ArtRes/CharRes/Hero/Alice/Mesh/SK_Alice_Default_Skeleton.uasset",
        "SilverPalace/Content/ArtRes/CharRes/Hero/Alice/Textures/T_Alice_D.uasset",
        "SilverPalace/Content/ArtRes/CharRes/Hero/Alice/Materials/MI_Alice_Body.uasset",
        "SilverPalace/Content/ArtRes/CharRes/Hero/Alice/Animations/AS_Alice_Idle.uasset",
        "SilverPalace/Content/Maps/MainCity.uasset",
    ]
    assert extract.candidate_packages(files) == ["SilverPalace/Content/ArtRes/CharRes/Hero/Alice/Mesh/SK_Alice_Default"]
    assert extract.character_label(files[0][:-7], "SK_Alice_Default") == ("Alice", "SK_Alice_Default")


def test_archive_scan_and_export_roundtrip(tmp_path, monkeypatch):
    import gzip
    from PIL import Image
    from polylode.core import paths
    from polylode.extractor import silver_palace_source as sp
    from polylode.silver_palace import extract

    monkeypatch.setattr(paths, "derived_root", lambda: tmp_path / "derived")
    settings = install(tmp_path)
    (tmp_path / "Silver Palace/SilverPalace/Content/Paks/version.txt").write_text("version: 1.0.1.0", encoding="utf-8")
    keys = tmp_path / "silver_palace_keys.json"
    keys.write_text(json.dumps({"mainKey": "0x" + "11" * 32, "dynamicKeys": []}), encoding="utf-8")
    reader = tmp_path / "wuwa.exe"
    reader.write_bytes(b"stub")
    dotnet = tmp_path / "dotnet"
    dotnet.mkdir()
    settings.tools.update({
        "silver_palace_keys": str(keys),
        "wuwa_reader": str(reader),
        "dotnet": str(dotnet),
    })

    pkg = "SilverPalace/Content/ArtRes/CharRes/Hero/Alice/Mesh/SK_Alice"

    def fake_run(_reader, _dotnet, _install, _keys, output, mode, argument=None, usmap=None, log=print):
        output = tmp_path / output if not isinstance(output, type(tmp_path)) else output
        output.mkdir(parents=True, exist_ok=True)
        if mode == "index":
            (output / "mount.json").write_text(json.dumps({
                "game": "SilverPalace",
                "usmap": str(usmap) if usmap else None,
                "mounted": [{"Path": "pakchunk19F-ArtResCharResHero-WindowsClient.utoc", "count": 2}],
                "unmounted": [{"Path": "pakchunk19F-ArtResCharResHeroSplit01-WindowsClient.utoc",
                               "guid": "638BB859435149047FC39D9BE30AC6C4"}],
            }), encoding="utf-8")
            (output / "files.txt").write_text(pkg + ".uasset\n", encoding="utf-8")
            return "Mounted=1 Unmounted=1 Files=1\n"
        if mode == "list-meshes":
            (output / "meshes.json").write_text(json.dumps({
                "meshes": [{"package": pkg, "name": "SK_Alice", "bones": 2}],
                "errors": [],
            }), encoding="utf-8")
            return "LIST_MESHES count=1 errors=0\n"
        if mode == "mesh":
            png = output / "T_Alice_D.png"
            Image.new("RGBA", (4, 4), (210, 180, 160, 255)).save(png)
            mat_path = output / "SilverPalace/Content/ArtRes/CharRes/Hero/Alice/MI_Alice.json"
            mat_path.parent.mkdir(parents=True, exist_ok=True)
            mat_path.write_text(json.dumps({
                "BlendMode": 0,
                "Properties": {},
                "Scalars": {"Roughness": 0.4},
                "Colors": {},
                "Textures": {"BaseColorMap": {"ObjectName": "Texture2D'T_Alice_D'",
                                              "ObjectPath": "SilverPalace/Content/T_Alice_D.0"}},
            }), encoding="utf-8")
            dump = {
                "schema": "wuwa_native_mesh_1121",
                "source": pkg + ".SK_Alice",
                "unit": "centimeter",
                "bones": [
                    {"name": "root", "parent": -1, "translation": [0, 0, 0],
                     "rotation_xyzw": [0, 0, 0, 1], "scale": [1, 1, 1]},
                    {"name": "spine", "parent": 0, "translation": [0, 0, 100],
                     "rotation_xyzw": [0, 0, 0, 1], "scale": [1, 1, 1]},
                ],
                "materials": [{
                    "SlotName": "Body",
                    "Material": {"ObjectPath": "SilverPalace/Content/ArtRes/CharRes/Hero/Alice/MI_Alice.0"},
                }],
                "morphs": [{
                    "name": "Blink",
                    "lods": [[
                        {"index": 0, "delta": [0, 0, 2], "normal_delta": [0, 0, 0]},
                    ]],
                }],
                "lods": [{
                    "source_lod": 0,
                    "indices": [0, 1, 2],
                    "sections": [{"MaterialIndex": 0, "FirstIndex": 0, "NumFaces": 1}],
                    "vertices": [
                        {"co": [0, 0, 0], "no": [0, 0, 1, 1], "tangent": [1, 0, 0, 1], "uv": [0, 0],
                         "influences": [{"Bone": 0, "Weight": 1.0}]},
                        {"co": [50, 0, 0], "no": [0, 0, 1, 1], "tangent": [1, 0, 0, 1], "uv": [1, 0],
                         "influences": [{"Bone": 1, "Weight": 1.0}]},
                        {"co": [0, 50, 100], "no": [0, 0, 1, 1], "tangent": [1, 0, 0, 1], "uv": [0, 1],
                         "influences": [{"Bone": 1, "Weight": 1.0}]},
                    ],
                    "extra_uvs": [],
                    "colors": [],
                }],
            }
            with gzip.open(output / "SK_Alice.source.json.gz", "wt", encoding="utf-8") as stream:
                json.dump(dump, stream)
            (output / "export.json").write_text(json.dumps([
                {"ObjectPath": "SilverPalace/Content/T_Alice_D.0", "Success": True, "DiskFilePaths": [str(png)]},
            ]), encoding="utf-8")
            return "Native mesh SK_Alice: 2 bones, 1 LOD\n"
        if mode == "metadata":
            folder = output / "SK_Alice"
            png = folder / "T_Alice_D.png"
            (folder / "texture_metadata.json").write_text(json.dumps([
                {"source": "SilverPalace/Content/T_Alice_D.0", "SRGB": True, "normal_map": False,
                 "compression": "TC_Default", "format": "PF_DXT5", "files": [str(png)]},
            ]), encoding="utf-8")
            (folder / "source_provenance.json").write_text(json.dumps([
                {"Path": pkg + ".uasset", "Size": 1024,
                 "archive": "pakchunk19F-ArtResCharResHero-WindowsClient.utoc", "sha256": "aa" * 32},
            ]), encoding="utf-8")
            return "METADATA_COMPLETED SK_Alice textures=1\n"
        raise AssertionError(f"unexpected mode {mode}")

    monkeypatch.setattr(extract, "run", fake_run)
    logs = []
    source = sp.SilverPalaceSource()
    models = source.scan(settings, logs.append)
    assert len(models) == 1
    model = models[0]
    assert model.ident == "SK_Alice" and model.character == "Alice" and model.detail["mode"] == "archive"
    assert any("638BB859435149047FC39D9BE30AC6C4" in line for line in logs)

    out = tmp_path / "export_out"
    out.mkdir()
    source.export(model, settings, out, ["glb", "fbx"], logs.append)
    gltf, _, _ = _read(out / "SK_Alice.glb")
    assert len(gltf["skins"][0]["joints"]) == 2
    assert gltf["meshes"][0]["primitives"][0]["targets"]
    assert (out / "SK_Alice.fbx").stat().st_size
    sidecar = json.loads((out / "SK_Alice.islandlife.json").read_text(encoding="utf-8"))
    assert sidecar["identity"]["game"] == "silver_palace"
    assert sidecar["identity"]["install"]["version"]["version"] == "1.0.1.0"
    assert sidecar["identity"]["source_files"][0]["files"][0]["sha256"] == "aa" * 32
    assert sidecar["humanoid"]["status"] == "missing"
    assert json.loads((out / "SK_Alice.shaders/materials.json").read_text(encoding="utf-8"))["materials"]


def test_hero_models_grouping_and_state_variants():
    from polylode.silver_palace import extract

    files = [
        "SilverPalace/Content/ArtRes/CharRes/Hero/Ashley/Default/Role/Meshes/Combat/SK_AshleyDefault_C_Body01.uasset",
        "SilverPalace/Content/ArtRes/CharRes/Hero/Ashley/Default/Role/Meshes/Combat/SK_AshleyDefault_C_Body01_Skeleton.uasset",
        "SilverPalace/Content/ArtRes/CharRes/Hero/Ashley/Default/Role/Meshes/Combat/SK_AshleyDefault_C_Face01.uasset",
        "SilverPalace/Content/ArtRes/CharRes/Hero/Ashley/Default/Role/Meshes/Combat/SK_AshleyDefault_C_Hair01.uasset",
        "SilverPalace/Content/ArtRes/CharRes/Hero/Ashley/Default/Role/Meshes/Combat/SK_AshleyDefault_C_Hat01.uasset",
        "SilverPalace/Content/ArtRes/CharRes/Hero/Hugin/Default/Role/Meshes/Combat/SK_HuginDefault_C_Body01.uasset",
        "SilverPalace/Content/ArtRes/CharRes/Hero/Hugin/Default/Role/Meshes/Combat/SK_HuginDefault_C_State01_Body01.uasset",
        "SilverPalace/Content/ArtRes/CharRes/Hero/Hugin/Default/Role/Meshes/Combat/SK_HuginDefault_C_Face01.uasset",
        "SilverPalace/Content/ArtRes/CharRes/Hero/Hugin/Default/Role/Meshes/Combat/SK_HuginDefault_C_Hair01.uasset",
        "SilverPalace/Content/ArtRes/CharRes/Hero/Hugin/Default/Role/Meshes/Combat/SK_HuginDefault_C_Hair02.uasset",
    ]
    models = extract.hero_models(files)
    by_id = {m["ident"]: m for m in models}
    assert set(by_id) == {"AshleyDefault", "HuginDefault", "HuginDefault_State01"}
    assert [p["slot"] for p in by_id["AshleyDefault"]["parts"]] == ["body", "face", "hair", "hat"]
    hugin_hairs = [p for p in by_id["HuginDefault"]["parts"] if p["slot"] == "hair"]
    assert [(p["ident"], p["hidden"]) for p in hugin_hairs] == [
        ("SK_HuginDefault_C_Hair01", False),
        ("SK_HuginDefault_C_Hair02", True),
    ]
    assert by_id["HuginDefault_State01"]["parts"][0]["ident"] == "SK_HuginDefault_C_State01_Body01"


def test_ue_package_path_humanoid_and_sidecar_roles():
    from polylode.interchange.sidecar import slot_role
    from polylode.silver_palace.source_scene import _pick_constant_color, _ue_package_path, humanoid

    assert _ue_package_path("/Game/ArtRes/CharRes/Hero/A/MI_A.0") == "SilverPalace/Content/ArtRes/CharRes/Hero/A/MI_A"
    assert _ue_package_path("/Engine/EngineResources/Default.0") == "Engine/Content/EngineResources/Default"
    assert _pick_constant_color({"Color": {"R": 4.0, "G": 1.6, "B": 1.2, "A": 1.0}}) is None
    assert _pick_constant_color({"BaseColor": {"R": 0.8, "G": 0.7, "B": 0.6, "A": 1.0}}) == [0.8, 0.7, 0.6, 1.0]

    bones = [
        {"name": "root", "parent": -1},
        {"name": "pelvis", "parent": 0},
        {"name": "spine_01", "parent": 1},
        {"name": "spine_02", "parent": 2},
        {"name": "spine_03", "parent": 3},
        {"name": "neck_01", "parent": 4},
        {"name": "head", "parent": 5},
        {"name": "clavicle_l", "parent": 4},
        {"name": "upperarm_l", "parent": 7},
        {"name": "lowerarm_l", "parent": 8},
        {"name": "hand_l", "parent": 9},
        {"name": "clavicle_r", "parent": 4},
        {"name": "upperarm_r", "parent": 11},
        {"name": "lowerarm_r", "parent": 12},
        {"name": "hand_r", "parent": 13},
        {"name": "thigh_l", "parent": 1},
        {"name": "calf_l", "parent": 15},
        {"name": "foot_l", "parent": 16},
        {"name": "ball_l", "parent": 17},
        {"name": "thigh_r", "parent": 1},
        {"name": "calf_r", "parent": 19},
        {"name": "foot_r", "parent": 20},
        {"name": "ball_r", "parent": 21},
    ]
    hum = humanoid(bones)
    assert hum["Hips"] == "pelvis" and hum["Head"] == "head" and hum["LeftToes"] == "ball_l"
    broken = [dict(b) for b in bones]
    broken[6]["parent"] = 0  # head directly under root instead of neck_01
    assert humanoid(broken) == {}

    def mat(bpo, bm=1):
        return {"native_material": {"BlendMode": bm, "Properties": {"BasePropertyOverrides": bpo}}}

    assert slot_role(mat({"ShadingModel": "MSM_LimitedLit", "LocalLightToonType": "SP_ToonType_NPR0"}))[0] == "hair"
    assert slot_role(mat({"ShadingModel": "MSM_LimitedLit", "LocalLightToonType": "SP_ToonType_NPR1"}))[0] == "body_skin"
    assert slot_role(mat({"ShadingModel": "MSM_LimitedLit", "LocalLightToonType": "SP_ToonType_NPR2",
                          "TranslucencyPass": "MTP_BeforeDOF"}))[0] == "face"
    assert slot_role(mat({"ShadingModel": "MSM_LimitedLit", "LocalLightToonType": "SP_ToonType_NPR2",
                          "TranslucencyPass": "MTP_BeforeDistortion", "BlendMode": "BLEND_Masked"}))[0] == "eye"
    assert slot_role(mat({"ShadingModel": "MSM_LimitedLit", "LocalLightToonType": "SP_ToonType_NPR2",
                          "TranslucencyPass": "MTP_BeforeDistortion", "BlendMode": "BLEND_Translucent"}, 2))[0] == "eye_overlay"
    assert slot_role(mat({"ShadingModel": "MSM_Unlit", "BlendMode": "BLEND_Modulate"}, 4))[0] == "overlay"
    assert slot_role(mat({"ShadingModel": "MSM_Unlit", "BlendMode": "BLEND_Translucent"}, 2))[0] == "effect"
    assert slot_role(mat({"ShadingModel": "MSM_LimitedLit"}))[0] == "clothing"


