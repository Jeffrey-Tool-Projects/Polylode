"""Convert a Silver Palace CUE4Parse mesh dump into Polylode's interchange scene (``source_document.json`` + ``.npz``).

Reuses Unreal Engine coordinate, rest-frame and skin-bound geometry math from ``wuthering_waves.source_scene``,
while preserving Silver Palace's native UE 5.4 material parameters and textures without assuming Wuthering Waves'
shader parameter names or Biped bone layout.
"""
from __future__ import annotations

import copy
import gzip
import json
import os
from pathlib import Path

import numpy as np

from ..wuthering_waves.source_scene import (
    C,
    bake_uniform,
    display_lengths,
    leader_subset,
    merge_materials,
    native_world,
    read,
    sha,
    validate_skin_bound,
)

#: Preferred UE5 diffuse/albedo texture slot names, checked in order (case-insensitive).
#: ``BaseMap`` is Silver Palace's front-face diffuse parameter; ``PM_Diffuse`` is CUE4Parse's fallback
#: (which may pick ``BaseMap_Backface`` on two-sided cloth materials) so it is checked after ``BaseMap``.
BASE_TEXTURE_NAMES = (
    "maintex",
    "basecolormap",
    "basecolor",
    "basemap",
    "albedomap",
    "albedo",
    "diffusemap",
    "diffuse",
    "colormap",
    "basetex",
    "base_color",
    "t_basecolor",
    "body_d",
    "face_d",
    "hair_d",
    "cloth_d",
    "d",
    "pm_diffuse",
)

#: UE5 Mannequin humanoid mapping checked against Silver Palace Hero rigs' actual parent hierarchy.
_MANNEQUIN_CORE = {
    "Hips": "pelvis",
    "Spine": "spine_01",
    "Chest": "spine_02",
    "UpperChest": "spine_03",
    "Neck": "neck_01",
    "Head": "head",
    "LeftShoulder": "clavicle_l",
    "LeftUpperArm": "upperarm_l",
    "LeftLowerArm": "lowerarm_l",
    "LeftHand": "hand_l",
    "RightShoulder": "clavicle_r",
    "RightUpperArm": "upperarm_r",
    "RightLowerArm": "lowerarm_r",
    "RightHand": "hand_r",
    "LeftUpperLeg": "thigh_l",
    "LeftLowerLeg": "calf_l",
    "LeftFoot": "foot_l",
    "LeftToes": "ball_l",
    "RightUpperLeg": "thigh_r",
    "RightLowerLeg": "calf_r",
    "RightFoot": "foot_r",
    "RightToes": "ball_r",
}
_MANNEQUIN_FINGERS = (
    ("Thumb", "thumb"),
    ("Index", "index"),
    ("Middle", "middle"),
    ("Ring", "ring"),
    ("Little", "pinky"),
)
_MANNEQUIN_CHAINS = (
    ("Hips", "Spine", "Chest", "UpperChest", "Neck", "Head"),
    ("UpperChest", "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand"),
    ("UpperChest", "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand"),
    ("Hips", "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "LeftToes"),
    ("Hips", "RightUpperLeg", "RightLowerLeg", "RightFoot", "RightToes"),
)


def _ue_package_path(object_path: str) -> str:
    """Normalize an Unreal ``ObjectPath`` (e.g. ``/Game/...`` or ``/Engine/...``) to the exported disk relative path."""
    pkg = object_path.rsplit(".", 1)[0].replace("\\", "/")
    if pkg.startswith("/Game/"):
        return "SilverPalace/Content/" + pkg[len("/Game/"):]
    if pkg.startswith("/Engine/"):
        return "Engine/Content/" + pkg[len("/Engine/"):]
    return pkg.lstrip("/")


def humanoid(bones: list[dict]) -> dict[str, str]:
    """Verify and return UE5 Mannequin humanoid bones if every required bone and ancestor chain holds."""
    by_lower = {b["name"].lower(): (index, b["name"]) for index, b in enumerate(bones)}
    if any(target not in by_lower for target in _MANNEQUIN_CORE.values()):
        return {}
    table = {human: by_lower[target][1] for human, target in _MANNEQUIN_CORE.items()}

    def is_ancestor(ancestor_idx: int, descendant_idx: int) -> bool:
        cursor = bones[descendant_idx]["parent"]
        while cursor >= 0:
            if cursor == ancestor_idx:
                return True
            cursor = bones[cursor]["parent"]
        return False

    for chain in _MANNEQUIN_CHAINS:
        for parent_human, child_human in zip(chain, chain[1:]):
            parent_idx = by_lower[table[parent_human].lower()][0]
            child_idx = by_lower[table[child_human].lower()][0]
            if not is_ancestor(parent_idx, child_idx):
                return {}

    for side, suffix in (("Left", "_l"), ("Right", "_r")):
        hand_idx = by_lower[table[f"{side}Hand"].lower()][0]
        for human_finger, bone_finger in _MANNEQUIN_FINGERS:
            names = [f"{bone_finger}_0{n}{suffix}" for n in (1, 2, 3)]
            if not all(name in by_lower for name in names):
                continue
            indices = [by_lower[name][0] for name in names]
            if (is_ancestor(hand_idx, indices[0])
                    and is_ancestor(indices[0], indices[1])
                    and is_ancestor(indices[1], indices[2])):
                for phalanx, name in zip(("Proximal", "Intermediate", "Distal"), names):
                    table[f"{side}{human_finger}{phalanx}"] = by_lower[name][1]
    return table
#: Tokens that indicate a texture is a mask/normal/lookup/VFX rather than base colour.
_NON_BASE_TOKENS = (
    "normal", "nrm", "bump", "mask", "ilm", "sdf", "ramp", "lut", "shadow", "rough",
    "metal", "ao", "occlusion", "emissive", "emission", "glow", "spec", "matcap", "flow",
    "height", "detail", "noise", "alpha", "opacity", "lightmap", "mix", "orm", "arm", "prm",
    "fire", "bubble", "ripple", "drip", "rain", "fx", "vfx", "trail", "glitter", "sparkle",
)


def _pick_base_texture(maps: dict[str, dict]) -> tuple[str | None, str]:
    if not maps:
        return None, "no_textures"
    by_lower = {key.lower(): key for key in maps}
    for wanted in BASE_TEXTURE_NAMES:
        if wanted in by_lower:
            return by_lower[wanted], "base_texture"
    # Fallback: an sRGB non-normal texture whose parameter name clearly indicates colour/albedo/diffuse.
    for key, info in maps.items():
        low = key.lower()
        if info.get("normal_map") or not info.get("srgb", True):
            continue
        if any(token in low for token in _NON_BASE_TOKENS):
            continue
        if any(token in low for token in ("base", "albedo", "diff", "color", "col", "main")):
            return key, "base_texture_inferred"
    # Final texture fallback: if there is exactly one sRGB non-normal map that is not an obvious mask.
    srgb_candidates = [key for key, info in maps.items()
                       if info.get("srgb", True) and not info.get("normal_map")
                       and not any(token in key.lower() for token in _NON_BASE_TOKENS)]
    if len(srgb_candidates) == 1:
        return srgb_candidates[0], "single_srgb_texture"
    return None, "unmapped_native_material"


def _pick_constant_color(colors: dict) -> list[float] | None:
    if not isinstance(colors, dict):
        return None
    by_lower = {key.lower(): key for key in colors}
    for wanted in ("basecolor", "base_color", "albedocolor", "diffusecolor", "tintcolor", "color"):
        if wanted in by_lower:
            value = colors[by_lower[wanted]]
            if isinstance(value, dict) and all(ch in value for ch in "RGBA"):
                rgba = [float(value[ch]) for ch in "RGBA"]
                # HDR VFX emission multipliers (RGB > 1.0) are shader-driven effects, not flat diffuse colours.
                if max(rgba[:3]) > 1.0:
                    continue
                return rgba
    return None


def material_record(native: dict, directory: Path, case: Path, used: bool) -> dict:
    """One UE5 material slot: its delivered PNG maps, selected preview base colour, and full native JSON."""
    pointer = native.get("Material")
    if not pointer:
        if used:
            return {"maps": {}, "base": None, "profile": "missing_material_slot", "constant_color": None,
                    "native_surface_unmapped": True, "native_material": {}, "unused": False}
        return {"maps": {}, "base": None, "unused": True}
    package = _ue_package_path(pointer["ObjectPath"])
    source = directory / (package + ".json")
    if not source.is_file():
        return {"maps": {}, "base": None, "profile": "missing_material_json", "constant_color": None,
                "native_surface_unmapped": True, "native_material": {"ObjectPath": pointer.get("ObjectPath")},
                "source_package": package, "unused": not used}
    data = read(source)
    meta_path = directory / "texture_metadata.json"
    textures = (
        {_ue_package_path(item["source"]).casefold(): item for item in read(meta_path)}
        if meta_path.is_file() else {}
    )
    maps = {}
    for key, texture in (data.get("Textures") or {}).items():
        if not texture or not isinstance(texture, dict):
            continue
        obj_path = texture.get("ObjectPath") or ""
        if not obj_path:
            continue
        target = textures.get(_ue_package_path(obj_path).casefold())
        if target is None:
            continue
        files = target.get("files") or []
        png = next((f for f in files if f.lower().endswith(".png")), None)
        if png is None:
            continue
        path = Path(png)
        if not path.is_file():
            continue
        same_drive = path.drive.lower() == Path(case).resolve().drive.lower()
        maps[key] = {
            "file": os.path.relpath(path, case) if same_drive else str(path),
            "srgb": bool(target.get("SRGB", True)),
            "normal_map": bool(target.get("normal_map", False)),
            "sha256": sha(path),
        }
    base, profile = _pick_base_texture(maps)
    constant = None if base is not None else _pick_constant_color(data.get("Colors") or {})
    if constant is not None:
        profile = "constant_color"
    unmapped = base is None and constant is None
    record = {
        "maps": maps,
        "base": base,
        "profile": profile,
        "constant_color": constant,
        "native_surface_unmapped": unmapped,
        "native_material": data,
        "source_json_sha256": sha(source),
        "source_package": package,
        "unused": not used,
    }
    overrides = (data.get("Properties") or {}).get("BasePropertyOverrides") or {}
    if overrides.get("TwoSided") or (data.get("Properties") or {}).get("TwoSided"):
        record["two_sided"] = True
    blend_mode = data.get("BlendMode")
    if blend_mode == 1 and base is not None:
        clip_value = overrides.get("OpacityMaskClipValue")
        record["cutoff"] = float(clip_value) if isinstance(clip_value, (int, float)) else 0.3333
    elif blend_mode == 2 and base is not None and constant is None:
        record.update(blend="alpha", alpha_from="a")
    elif blend_mode == 3:
        record.update(blend="add")
    elif blend_mode == 4:
        record.update(blend="multiply")
    return record


def prepare(directory: Path, case: Path, ident: str, *, auxiliary: bool = False) -> Path:
    """Write ``case/<ident>.npz`` and ``case/source_document.json`` from a CUE4Parse mesh dump in *directory*."""
    case.mkdir(parents=True, exist_ok=True)
    source = directory / f"{ident}.source.json.gz"
    if not source.is_file():
        dumps = sorted(directory.glob("*.source.json.gz"))
        if len(dumps) != 1:
            raise ValueError(f"{directory}: expected one *.source.json.gz mesh dump, found {len(dumps)}")
        source = dumps[0]
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        native = json.load(stream)
    bones = [{"name": b["name"], "parent": b["parent"]} for b in native["bones"]]
    world = native_world(native["bones"])
    native_rest = world.copy()
    world, scale_proof, native_skin, baked_skin = bake_uniform(world, bones)
    hum = {} if auxiliary else humanoid(bones)
    children = [[j for j, b in enumerate(bones) if b["parent"] == index] for index in range(len(bones))]
    lengths = []
    for index, bone in enumerate(bones):
        spans = [np.linalg.norm(world[child, :3, 3] - world[index, :3, 3]) for child in children[index]]
        spans = [length for length in spans if length > 1e-8]
        parent = bone["parent"]
        if not spans and parent >= 0:
            spans = [np.linalg.norm(world[parent, :3, 3] - world[index, :3, 3])]
        lengths.append(min(spans) if spans and min(spans) > 1e-8 else .005)
    arrays = {"bone_rest": world, "bone_native_rest": native_rest}
    lod = native["lods"][0]
    vertices = lod["vertices"]
    co = np.asarray([v["co"] for v in vertices], dtype=np.float64) @ C.T * .01
    no = np.asarray([v["no"][:3] for v in vertices], dtype=np.float64) @ C.T
    tan = np.asarray([v["tangent"] for v in vertices], dtype=np.float64)
    tan[:, :3] = tan[:, :3] @ C.T
    faces = np.asarray(lod["indices"], dtype=np.int32).reshape(-1, 3)
    arrays["bone_length"], length_proof = display_lengths(np.array(lengths), world, co, faces)
    columns = max((len(v["influences"]) for v in vertices), default=1)
    joints = np.zeros((len(vertices), columns), dtype=np.int32)
    weights = np.zeros_like(joints, dtype=np.float32)
    for index, vertex in enumerate(vertices):
        for column, influence in enumerate(vertex["influences"]):
            joints[index, column] = influence["Bone"]
            weights[index, column] = influence["Weight"]
    weight_sums = weights.sum(1)
    if not np.all(np.abs(weight_sums - 1) < 2e-5):
        raise ValueError(f"{ident}: weights that do not sum to one")
    validate_skin_bound(scale_proof, native_skin, baked_skin, co, joints, weights)
    slots = np.full(len(faces), -1, dtype=np.int32)
    for section in lod["sections"]:
        first = section["FirstIndex"] // 3
        last = first + section["NumFaces"]
        if not np.all(slots[first:last] == -1):
            raise ValueError(f"{ident}: two sections share faces")
        slots[first:last] = section["MaterialIndex"]
    if not np.all(slots >= 0):
        raise ValueError(f"{ident}: faces in no section")
    arrays.update(p0_co=co.astype(np.float32), p0_no=no.astype(np.float32), p0_tan=tan.astype(np.float32),
                  p0_tri=faces, p0_slot=slots, p0_jnt=joints, p0_wgt=weights)
    uvs = [np.asarray([v["uv"] for v in vertices], dtype=np.float64)]
    uvs.extend(np.asarray([[value["U"], value["V"]] for value in channel], dtype=np.float64)
               for channel in (lod.get("extra_uvs") or []))
    for channel, values in enumerate(uvs):
        values[:, 1] = 1 - values[:, 1]
        arrays[f"p0_uv{channel}"] = values.astype(np.float32)
    if lod.get("colors"):
        arrays["p0_col"] = np.asarray([[v[key] for key in "RGBA"] for v in lod["colors"][0]["Colors"]],
                                      dtype=np.float32) / 255
    shape_names = []
    for morph in (native.get("morphs") or []):
        lods = morph.get("lods") or []
        source_lod = lod.get("source_lod", 0)
        deltas = lods[source_lod] if source_lod < len(lods) else []
        if not deltas:
            continue
        index = len(shape_names)
        shape_names.append(morph["name"])
        arrays[f"p0_s{index}_idx"] = np.asarray([value["index"] for value in deltas], dtype=np.int32)
        arrays[f"p0_s{index}_delta"] = (np.asarray([value["delta"] for value in deltas], dtype=np.float64)
                                        @ C.T * .01).astype(np.float32)
    used_slots = set(int(s) for s in np.unique(slots))
    raw_materials = native.get("materials") or []
    materials = {}
    slot_names = []
    for index, item in enumerate(raw_materials):
        slot_name = item.get("SlotName") or f"material_{index}"
        if slot_name in materials:
            slot_name = f"{slot_name}_{index}"
        slot_names.append(slot_name)
        materials[slot_name] = material_record(item, directory, case, index in used_slots)
    part = {
        "name": ident,
        "materials": slot_names,
        "uvs": list(range(len(uvs))),
        "colors": bool(lod.get("colors")),
        "tangents": True,
        "shapes": shape_names,
        "hidden": False,
    }
    document = {
        "name": ident + "_Rig",
        "bones": bones,
        "humanoid": hum,
        "parts": [part],
        "materials": materials,
        "arrays": ident + ".npz",
        "source": str(source),
        "source_sha256": sha(source),
        "coordinate_transform": C.tolist(),
        "unit_scale": .01,
        "source_bones": native["bones"],
        "uniform_rest_scale_bake": scale_proof,
        "bone_display_precision": length_proof,
    }
    np.savez_compressed(case / (ident + ".npz"), **arrays)
    doc_path = case / "source_document.json"
    doc_path.write_text(json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8")
    return doc_path


def _rebase_material_paths(document: dict, from_dir: Path, to_dir: Path) -> None:
    """Adjust relative texture paths in *document* when copying a prepared part into an assembled case folder."""
    from_resolved = from_dir.resolve()
    to_resolved = to_dir.resolve()
    for record in document["materials"].values():
        for entry in (record.get("maps") or {}).values():
            raw = entry.get("file")
            if not raw:
                continue
            path = Path(raw)
            resolved = path if path.is_absolute() else (from_resolved / path).resolve()
            same_drive = resolved.drive.lower() == to_resolved.drive.lower()
            entry["file"] = os.path.relpath(resolved, to_resolved) if same_drive else str(resolved)


def _merge_part_skeleton(part_ident: str, part_bones: list[dict], part_rests: np.ndarray,
                         part_lengths: np.ndarray, combined_bones: list[dict],
                         combined_world: list[np.ndarray], combined_lengths: list[float]) -> tuple[np.ndarray, dict]:
    """Map *part_bones* onto *combined_bones*, appending any part-only child bones under their shared ancestor."""
    lookup = {bone["name"]: index for index, bone in enumerate(combined_bones)}
    if all(bone["name"] in lookup for bone in part_bones):
        return leader_subset(part_ident, part_bones, part_rests, combined_bones, np.asarray(combined_world))

    remap = np.full(len(part_bones), -1, dtype=np.int32)
    shared_joint_errors: list[float] = []
    shared_frame_errors: list[float] = []
    appended = 0
    for idx, bone in enumerate(part_bones):
        name = bone["name"]
        if name in lookup:
            target = lookup[name]
            joint_err = float(np.linalg.norm(part_rests[idx, :3, 3] - combined_world[target][:3, 3]) * 1000)
            frame_err = float(np.abs(part_rests[idx, :3, :3] - combined_world[target][:3, :3]).max())
            if joint_err > .05:
                raise ValueError(f"{part_ident}: shared bone {name} is {joint_err:.4f} mm off the primary's")
            if frame_err > 5e-4:
                raise ValueError(f"{part_ident}: shared bone {name} rest frame differs by {frame_err:.2e}")
            shared_joint_errors.append(joint_err)
            shared_frame_errors.append(frame_err)
            remap[idx] = target
        else:
            parent_local = bone["parent"]
            parent_target = int(remap[parent_local]) if parent_local >= 0 else -1
            if parent_local >= 0 and parent_target < 0:
                raise ValueError(f"{part_ident}: bone {name} appears before its parent")
            new_idx = len(combined_bones)
            combined_bones.append({"name": name, "parent": parent_target})
            combined_world.append(part_rests[idx])
            combined_lengths.append(float(part_lengths[idx]))
            lookup[name] = new_idx
            remap[idx] = new_idx
            appended += 1
    if not shared_joint_errors:
        raise ValueError(f"{part_ident} shares no bones with the primary skeleton")
    return remap, dict(
        joint_offset_mm=max(shared_joint_errors),
        rest_frame_difference=max(shared_frame_errors),
        leader_pose_bones=len(shared_joint_errors),
        appended_bones=appended,
        primary_bones=len(combined_bones),
        method="shared bones matched by name and verified within 0.05 mm; extra part bones appended under shared parent",
    )


def assemble(sources: Path, cases: Path, ident: str, parts: list[dict]) -> Path:
    """Assemble modular Silver Palace Hero parts (body, face, hair, hat, …) into one interchange scene."""
    if not parts:
        raise ValueError(f"{ident}: no parts to assemble")
    part_idents = [part.get("ident") or part["package"].rsplit("/", 1)[-1] for part in parts]
    for index, part_ident in enumerate(part_idents):
        prepare(sources / part_ident, cases / "_parts" / part_ident, part_ident, auxiliary=index > 0)

    case = cases / ident
    case.mkdir(parents=True, exist_ok=True)
    primary_dir = cases / "_parts" / part_idents[0]
    document = read(primary_dir / "source_document.json")
    _rebase_material_paths(document, primary_dir, case)
    arrays = dict(np.load(primary_dir / document["arrays"]))
    document["name"] = ident + "_Rig"
    document["arrays"] = ident + ".npz"

    combined_bones = copy.deepcopy(document["bones"])
    combined_world = list(arrays["bone_native_rest"].copy())
    combined_lengths = list(arrays["bone_length"].copy())
    composition = []
    shared_reference_bounds = []

    for index, (part_ident, spec) in enumerate(zip(part_idents, parts)):
        folder = cases / "_parts" / part_ident
        source_document = read(folder / "source_document.json")
        _rebase_material_paths(source_document, folder, case)
        source_arrays = dict(np.load(folder / source_document["arrays"]))
        composition.append({
            "ident": part_ident,
            "package": spec["package"],
            "slot": spec.get("slot"),
            "hidden": bool(spec.get("hidden")),
            "native_source": source_document["source"],
            "native_source_sha256": source_document["source_sha256"],
        })
        if index == 0:
            document["parts"][0]["hidden"] = bool(spec.get("hidden"))
            continue

        part = copy.deepcopy(source_document["parts"][0])
        part["hidden"] = bool(spec.get("hidden"))
        if part["hidden"]:
            part["hidden_by"] = ["alternate"]

        if source_document["bones"] == combined_bones[:len(source_document["bones"])] and len(source_document["bones"]) == len(combined_bones):
            joint_error = float(np.linalg.norm(
                source_arrays["bone_native_rest"][:, :3, 3] - np.asarray(combined_world)[:, :3, 3], axis=1
            ).max() * 1000)
            if joint_error > .01:
                raise ValueError(f"{part_ident}: its joints are {joint_error:.4f} mm off the primary's")
            shared_reference_bounds.append(dict(ident=part_ident, joint_offset_mm=joint_error, source_vertices_unchanged=True))
            values = {key: value for key, value in source_arrays.items() if key.startswith("p0_")}
        else:
            remap, proof_of_merge = _merge_part_skeleton(
                part_ident,
                source_document["bones"],
                source_arrays["bone_native_rest"],
                source_arrays["bone_length"],
                combined_bones,
                combined_world,
                combined_lengths,
            )
            shared_reference_bounds.append(dict(ident=part_ident, source_vertices_unchanged=True, **proof_of_merge))
            values = {key: value for key, value in source_arrays.items() if key.startswith("p0_")}
            values["p0_jnt"] = remap[source_arrays["p0_jnt"]]

        merge_materials(document, source_document, part)
        document["parts"].append(part)
        for key, value in values.items():
            arrays[f"p{index}_" + key[3:]] = value

    document["bones"] = combined_bones
    arrays["bone_native_rest"] = np.asarray(combined_world)
    arrays["bone_rest"], proof, native_skin, baked_skin = bake_uniform(arrays["bone_native_rest"], document["bones"])
    points, faces, offset, part_bounds = [], [], 0, []
    for index in range(len(document["parts"])):
        co, tri = arrays[f"p{index}_co"], arrays[f"p{index}_tri"]
        part_proof = proof.copy()
        validate_skin_bound(part_proof, native_skin, baked_skin, co, arrays[f"p{index}_jnt"], arrays[f"p{index}_wgt"])
        part_bounds.append(dict(part=document["parts"][index]["name"],
                                error_mm=part_proof["all_native_vertices_rotation_skin_error_mm"]))
        points.append(co)
        faces.append(tri + offset)
        offset += len(co)
    arrays["bone_length"], length_proof = display_lengths(
        np.asarray(combined_lengths), arrays["bone_rest"], np.concatenate(points), np.concatenate(faces)
    )
    document.update(
        source_composition=composition,
        uniform_rest_scale_bake=proof,
        bone_display_precision=length_proof,
        native_part_rotation_skin_bounds=part_bounds,
        shared_reference_bounds=shared_reference_bounds,
    )
    from ..interchange.split import by_material
    document, arrays = by_material(document, arrays)
    np.savez_compressed(case / document["arrays"], **arrays)
    doc_path = case / "source_document.json"
    doc_path.write_text(json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8")
    return doc_path
