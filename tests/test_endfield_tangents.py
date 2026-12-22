"""Endfield's own tangents, from the game's mesh to the exported file."""
import json

import numpy as np
import pytest

from polylode.endfield import unitymesh


def _document(**more):
    """A triangle facing Unity's viewer (−Z), u along +X and v along +Y: T = +X, and cross(N, T) · w = +Y wants w = −1."""
    return {"m_Name": "tri", "m_VertexCount": 3, "m_Vertices": [0, 0, 0, 0, 1, 0, 1, 0, 0],
            "m_Normals": [0, 0, -1] * 3, "m_UV0": [0, 0, 0, 1, 1, 0], "m_Tangents": [1, 0, 0, -1] * 3,
            "m_Indices": [0, 1, 2], **more,
            "m_SubMeshes": [{"topology": "Triangles", "indexCount": 3, "firstVertex": 0, "vertexCount": 3,
                             "baseVertex": 0}]}


def test_the_games_tangents_are_read_and_still_point_along_u_and_v():
    mesh = unitymesh.read_mesh(_document())
    tangents = mesh.streams["tangents"]
    a, b, c = mesh.positions                                     # v grows from a to b, u from a to c
    assert np.allclose(tangents[0, :3], c - a)
    assert np.allclose(np.cross(mesh.normals[0], tangents[0, :3]) * tangents[0, 3], b - a)


@pytest.mark.parametrize("stream", [None, [], [1, 0, 0] * 3, [float("nan"), 0, 0, 1] * 3])
def test_a_mesh_without_whole_tangents_is_read_without_them(stream):
    assert "tangents" not in unitymesh.read_mesh(_document(m_Tangents=stream)).streams


@pytest.mark.parametrize("reading, fails, converted", [(None, False, True), (unitymesh.READING, False, False),
                                                       (None, True, True)])
def test_a_model_stored_by_an_earlier_version_is_read_again(tmp_path, monkeypatch, reading, fails, converted):
    from polylode.endfield import store
    from polylode.extractor import endfield_source as E
    from polylode.extractor.settings import Settings
    from polylode.extractor.sources import ExtractorError, Model
    monkeypatch.setenv("ISLANDLIFE_DERIVED_ROOT", str(tmp_path))
    monkeypatch.setattr(store, "has", lambda *_: True)
    monkeypatch.setattr(store, "read_extra", lambda *_: {} if reading is None else {"reading": reading})
    asked = []

    def convert(self, model, settings, log, again=False):
        asked.append(again)
        if fails:
            raise ExtractorError("no installation")

    monkeypatch.setattr(E.EndfieldSource, "_convert", convert)
    monkeypatch.setattr(E, "write_files", lambda *_a, **_k: ["written"])
    said = []
    out = E.EndfieldSource().export(Model("endfield", "chr_0001_x_postmodel", "x", "", {}),
                                    Settings(poses=False, expressions=False), tmp_path, ["glb"], said.append)
    assert out == ["written"]
    assert asked == ([True] if converted else [])
    assert any("no installation" in line for line in said) is fails


def test_the_exported_glb_keeps_them(tmp_path):
    from test_interchange_glb import _scene
    from polylode.interchange import glb
    document, arrays = _scene(tmp_path)
    count = len(arrays["p0_co"])
    document["parts"][0]["tangents"] = True
    arrays["p0_tan"] = np.tile(np.float32([1, 0, 0, -1]), (count, 1))
    glb.write(document, arrays, tmp_path, tmp_path / "out.glb")
    data = (tmp_path / "out.glb").read_bytes()
    gltf = json.loads(data[20:20 + int.from_bytes(data[12:16], "little")])
    assert "TANGENT" in gltf["meshes"][0]["primitives"][0]["attributes"]
