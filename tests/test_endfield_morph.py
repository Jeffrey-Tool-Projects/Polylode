"""Endfield face configs: a control's record in the earlier layout and in the one of the game's 2026-11 update."""
import struct
from types import SimpleNamespace

import pytest

from polylode.endfield import morph

SMILE = (111, 70, .001, 0, 0, 5, 8, 0, 0, 0, 0)
PARAM = 900


def _control(index, entries=(), shapes=None, tail=b""):
    """*shapes*: None in the earlier layout, else the ``(id, name hash, weight)`` list after the bones."""
    blob = struct.pack("<5i", index, 12, -6, 1, len(entries)) + b"".join(struct.pack("<2i9f", *e) for e in entries)
    if shapes is not None:
        blob += struct.pack("<i", len(shapes)) + b"".join(struct.pack("<iif", *shape) for shape in shapes)
    return blob + tail


def _document(records):
    zero, one = {"x": 0, "y": 0, "z": 0}, {"x": 1, "y": 1, "z": 1}
    raw, refs = b"\0" * 16, [{"rid": PARAM, "type": {"class": "SkMorphShaderParamFloat"}, "dataOffset": 0,
                             "dataLength": 0, "data": {"_paramName": "_Blend"}}]
    for index, (_name, kind, blob) in enumerate(records):
        refs.append({"rid": index, "type": {"class": kind}, "dataOffset": len(raw), "dataLength": len(blob), "data": {}})
        raw += blob
    return {"m_Name": "face", "dataType": morph.FACE, "avatar": {"m_FileID": 1, "m_PathID": 5},
            "data": {"allBoneNames": ["lid"], "blendShapeNames": ["eye"],
                     "basePoseConfig": [{"boneNameHash": 111, "position": zero, "rotation": zero, "scale": one}],
                     "morphMappingNames": [r[0] for r in records], "morphMappingCfgs": [{"rid": i} for i in range(len(records))]},
            "references": {"RefIds": refs}}, raw


BONES, VALUE = "SkeletalMorphMappingData", "SkeletalMorphShaderPropMappingData"
DRIVEN = struct.pack("<iq", 0, PARAM)


def _table(shapes, smile_shapes=None):
    return morph.config(*_document([("smile", BONES, _control(0, [SMILE], smile_shapes or shapes)),
                                    ("rest", BONES, _control(1, [], shapes)),
                                    ("shader", VALUE, _control(2, [], shapes, DRIVEN))]))


def test_both_layouts_give_the_same_controls():
    old, new = _table(None), _table([])
    assert old == new
    assert old["controls"]["smile"]["bones"][0][1][3:5] == [5, 8] and old["controls"]["rest"]["bones"] == []
    assert old["params"] == {"shader": ["_Blend", 0]}


def test_a_controls_blend_shapes_are_kept_beside_its_bones():
    table = _table([], [(0, -42, .5)])
    assert table["controls"]["smile"]["blendShapes"] == [{"blendShapeID": 0, "blendShapeNameHash": -42, "maxWeight": .5}]
    assert table["controls"]["smile"]["bones"] == _table([])["controls"]["smile"]["bones"]
    assert table["blendShapeNames"] == ["eye"]


@pytest.mark.parametrize("record", [
    _control(0, [SMILE], [], b"\0\0\0"), _control(0, [SMILE])[:-4], _control(0, [SMILE], [(0, 1, 1)])[:-4],
    _control(0, [SMILE], [(3, 1, 1)])])
def test_a_record_of_another_length_or_an_unknown_shape_is_refused(record):
    with pytest.raises(morph.MorphError):
        morph.config(*_document([("smile", BONES, record)]))


def test_an_install_without_emotions_leaves_the_stored_ones(tmp_path, monkeypatch):
    from polylode.endfield import pipeline
    monkeypatch.setattr(morph, "folder", lambda: tmp_path)
    morph.write_poses({"happy": {"controls": {}}}, {"o": {"controls": {}}})
    job = object.__new__(pipeline.Pipeline)
    job.stage = tmp_path / "stage"
    monkeypatch.setattr(job, "_stage_morphs", lambda *_args: (None, []))
    job.convert_morphs()
    assert list(morph.emotions()) == ["happy"] and list(morph.poses()) == ["o"]


def test_a_config_whose_avatar_is_not_in_the_maps_fails_alone(tmp_path, monkeypatch):
    from polylode.endfield import pipeline
    monkeypatch.setattr(morph, "folder", lambda: tmp_path)
    job = object.__new__(pipeline.Pipeline)
    job.stage, job.cabs = tmp_path / "stage", pipeline.CabIndex({})
    doc, raw = _document([("smile", BONES, _control(0, [SMILE], []))])
    doc["avatar"]["m_FileID"] = 0
    (tmp_path / "face.dat").write_bytes(raw)
    staged = SimpleNamespace(json=lambda _ref: doc, path=lambda *_: tmp_path / "face.dat")
    monkeypatch.setattr(job, "_stage_morphs", lambda _like, _out, raw: (staged, [SimpleNamespace(cab="gone")] if raw else []))
    assert "gone" in job.convert_morphs().failed["face"]
