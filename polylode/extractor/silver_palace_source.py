"""Silver Palace install inventory and user-supplied Polylode interchange scenes."""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

from .sources import ExtractorError, Model, PathSpec, require, write_own

INSTALL = PathSpec("silver_palace", "Silver Palace", "dir", install=True, marker="SilverPalace/Content/Paks")
SCENES = PathSpec("silver_palace_scenes", "Silver Palace · scene.json", "dir",
                  hint="<folder>/<character>/scene.json")


def inventory(root: Path) -> dict[str, int]:
    counts = dict(Hero=0, Shader=0, encrypted=0, invalid=0)
    packages = {key: set() for key in ("Hero", "NPC", "Boss", "Mob", "EnvAnimals", "Common")}
    for base in ("Content/Paks", "Saved/Paks", "Saved/PersistentDownloadDir/Paks"):
        for path in (root / "SilverPalace" / base).rglob("*.utoc"):
            name = path.name.casefold()
            shader = "-shaderbytecode-" in name
            if not shader and "-artrescharres" not in name:
                continue
            kind = next((key for key in packages if "-artrescharres" + key.lower() in name), "Common")
            with path.open("rb") as stream:
                header = stream.read(144)
                if len(header) != 144 or header[:16] != b"-==--==--==--==-" or header[16] != 7:
                    counts["invalid"] += 1
                    continue
                size, entries = struct.unpack_from("<II", header, 20)
                if size != 144 or entries > (path.stat().st_size - size) // 12:
                    counts["invalid"] += 1
                    continue
                if shader:
                    counts["Shader"] += 1
                else:
                    # UE5 export-bundle IDs identify packages, including non-mesh assets.
                    # A patch may repeat an ID. Bulk chunks have their own type.
                    ids = struct.iter_unpack("<QHBB", stream.read(entries * 12))
                    packages[kind].update(index for index, _, _, tag in ids if tag == 1)
                    if kind == "Hero":
                        counts["Hero"] += 1
                if shader or kind == "Hero":
                    counts["encrypted"] += bool(header[80] & 2)
    counts.update({key + "Packages": len(ids) for key, ids in packages.items()})
    counts["CharacterPackages"] = len(set().union(*packages.values()))
    return counts


def _scene(root: Path, ident: str):
    if not ident or ident in (".", "..") or Path(ident).name != ident or ":" in ident:
        raise ExtractorError("Invalid Silver Palace scene name")
    folder = (root / ident).resolve()
    if folder.parent != root.resolve():
        raise ExtractorError("Scene outside source folder")

    def local(name):
        path = (folder / name).resolve()
        if not path.is_relative_to(folder) or not path.is_file():
            raise ExtractorError(f"{ident}: invalid scene resource {name}")
        return path

    path = local("scene.json")
    doc = json.loads(path.read_text(encoding="utf8"))
    if not doc.get("bones") or not doc.get("parts") or not doc.get("name"):
        raise ExtractorError(f"{ident}: missing rig, parts or name")
    files = [path, local(doc["arrays"])]
    for record in doc["materials"].values():
        for texture in record.get("maps", {}).values():
            if texture.get("file"):
                files.append(local(texture["file"]))
    digest = hashlib.sha256()
    for resource in sorted(set(files)):
        with resource.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return path, doc, digest.hexdigest()


class SilverPalaceSource:
    id = INSTALL.key
    label = "Silver Palace"
    paths = (INSTALL, SCENES)

    def scan(self, settings, log):
        root = require(settings, INSTALL)
        log("Silver Palace · IoStore " + " ".join(f"{k}={v}" for k, v in inventory(root).items()))
        if not settings.tool(SCENES.key):
            log("Silver Palace · No interchange scenes configured. Encrypted containers are not models.")
            return []
        scenes = require(settings, SCENES)
        models = []
        for path in sorted(scenes.glob("*/scene.json")):
            ident = path.parent.name
            try:
                _, doc, digest = _scene(scenes, ident)
            except (ExtractorError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                log(f"{ident}: {exc}")
                continue
            models.append(Model(self.id, ident, doc["name"], detail={"sha256": digest}))
        return models

    def export(self, model, settings, output, formats, log):
        if not formats or set(formats) - {"fbx", "glb"}:
            raise ExtractorError("Silver Palace: select GLB or FBX")
        path, doc, digest = _scene(require(settings, SCENES), model.ident)
        if model.source != self.id or digest != model.detail.get("sha256"):
            raise ExtractorError("Silver Palace: scene changed, scan again")
        identity = {"game": self.id, "polylode_ident": model.ident, "character": doc["name"],
                    "scene_sha256": digest}
        return write_own(formats, path, output, model.ident, None, log, export_shaders=settings.export_shaders,
                         sidecar={"identity": identity, "humanoid": {"basis": "interchange scene"}})
