"""Where an Endfield prefab's face was made: its face renderers' model and that model's Avatar (IslandLife §7.1614).

A morph config is filed under the model its Avatar belongs to; a prefab can wear another model's head on its own
Avatar's skeleton (EndminF unmasked), so the face's config is looked up by the face renderers' model.
"""
from types import SimpleNamespace

import pytest

from polylode.endfield import morph, pipeline, poses

ACTOR = "assets/beyond/arts/entity/actor/girl/endminf/models/sk_actor_endminf_01.fbx"
NPC = "assets/beyond/arts/entity/npc/major/girl/endminfunmasked/models/sk_npc_major_endminfunmasked_01.fbx"


def _row(node, cab, containers):
    return {"node": node, "mesh": {"cab": cab, "path_id": 7}, "containers": containers}


def _avatars(table):
    def avatar_of(cab):
        if cab not in table:
            raise LookupError(f"{cab} holds 0 Avatars, expected 1")
        return table[cab]
    return avatar_of


def test_the_face_renderers_model_and_its_avatar_are_read_off_their_meshes():
    npc_avatar = {"cab": "CAB-npc", "path_id": -2}
    found = pipeline.face_source([_row("Mesh_all/lod0/face", "CAB-npc", [NPC]),
                                  _row("Mesh_all/lod0/brow_02", "CAB-npc", [NPC])], _avatars({"CAB-npc": npc_avatar}))
    assert found["model"] == NPC and found["avatar"] == npc_avatar and "reason" not in found
    assert [row["node"] for row in found["renderers"]] == ["Mesh_all/lod0/face", "Mesh_all/lod0/brow_02"]
    assert found["basis"] == pipeline.FACE_SOURCE_BASIS


def test_no_face_renderer_or_meshes_of_several_models_name_no_model():
    none = pipeline.face_source([], _avatars({}))
    assert none["model"] is None and none["renderers"] == [] and "face shader" in none["reason"]
    split = pipeline.face_source([_row("a", "CAB-npc", [NPC]), _row("b", "CAB-actor", [ACTOR])],
                                 _avatars({"CAB-npc": {"cab": "CAB-npc", "path_id": 1},
                                           "CAB-actor": {"cab": "CAB-actor", "path_id": 2}}))
    assert split["model"] is None and "not under one model asset" in split["reason"]
    shared = pipeline.face_source([_row("a", "CAB-x", [NPC, ACTOR])], _avatars({"CAB-x": {"cab": "CAB-x", "path_id": 1}}))
    assert shared["model"] is None and "not under one model asset" in shared["reason"]


def test_a_face_model_without_one_avatar_is_said_not_given_another():
    found = pipeline.face_source([_row("a", "CAB-npc", [NPC])], _avatars({}))
    assert found["model"] == NPC and found["avatar"] is None and "0 Avatars" in found["reason"]
    two = pipeline.face_source([_row("a", "CAB-1", [NPC]), _row("b", "CAB-2", [NPC])],
                               _avatars({"CAB-1": {"cab": "CAB-1", "path_id": 1}, "CAB-2": {"cab": "CAB-2", "path_id": 1}}))
    assert two["model"] is None and "different Avatars" in two["reason"]


def test_the_config_is_looked_up_by_the_face_model_and_by_the_prefabs_avatar_only_without_one(monkeypatch):
    filed = {NPC: [{"kind": 0, "name": "npc"}], ACTOR: [{"kind": 0, "name": "actor"}]}
    monkeypatch.setattr(morph, "for_model", lambda model: filed.get(model, []))
    face = {"model": NPC, "renderers": [_row("face", "CAB-npc", [NPC])]}
    assert morph.for_actor({"model": ACTOR, "face_source": face}) == filed[NPC]
    assert morph.for_actor({"model": ACTOR, "face_source": {"model": None, "renderers": []}}) == filed[ACTOR]
    assert morph.for_actor({"model": ACTOR}) == filed[ACTOR]                 # converted before it was read
    assert morph.for_actor({"model": ACTOR, "face_source": face, "face_morphs": [{"own": 1}]}) == [{"own": 1}]
    with pytest.raises(morph.MorphError, match="cannot be told"):
        morph.for_actor({"model": ACTOR, "face_source": {"model": None, "reason": "two models",
                                                         "renderers": [_row("a", "x", [NPC]), _row("b", "y", [ACTOR])]}})


def test_an_untold_face_model_is_recorded_in_the_document_not_raised():
    document, lines = {"animations": []}, []
    extra = {"model": ACTOR, "face_source": {"model": None, "reason": "two models", "renderers": [{"node": "a"}]}}
    assert poses.add_expressions(document, {}, None, [], extra, None, lines.append) == 0
    assert "two models" in document["expression_failure"] and any("two models" in line for line in lines)


def test_the_identity_names_the_face_model_and_hashes_its_files(monkeypatch, tmp_path):
    from polylode.endfield import store
    from polylode.extractor import identity
    seen = {}
    monkeypatch.setattr(pipeline, "select", lambda assets, kinds: [])
    monkeypatch.setattr(store, "read_item", lambda kind, ident: SimpleNamespace(pieces=[]))
    monkeypatch.setattr(identity, "bundle_slices", lambda cabs, names, install: seen.setdefault("names", names))
    monkeypatch.setattr(identity, "steam_build", lambda install: None)
    face = {"model": NPC, "avatar": {"cab": "CAB-npc", "path_id": -2},
            "renderers": [_row("face", "CAB-mesh", [NPC])]}
    model = SimpleNamespace(ident="chr_x", character="x", outfit="", detail={"container": "x.prefab"})
    extra = {"model": ACTOR, "avatar": {"cab": "CAB-actor", "path_id": 1}, "face_source": face}
    stated = identity.endfield_statement(model, tmp_path, SimpleNamespace(assets=None, cabs=None), extra,
                                         tmp_path / "chr_x.npz")["identity"]
    assert stated["model_id"]["face"] == face and stated["model_id"]["model_asset"] == ACTOR
    assert seen["names"] == ["CAB-actor", "CAB-mesh", "CAB-npc"]
    older = identity.endfield_statement(model, tmp_path, SimpleNamespace(assets=None, cabs=None),
                                        {"model": ACTOR, "avatar": {"cab": "CAB-actor", "path_id": 1}},
                                        tmp_path / "chr_x.npz")["identity"]
    assert older["model_id"]["face"]["model"] is None and "before" in older["model_id"]["face"]["reason"]
