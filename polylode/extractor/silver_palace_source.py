"""Silver Palace install inventory, CUE4Parse encrypted archive reading, and user-supplied interchange scenes."""
from __future__ import annotations

import hashlib
import json
import shutil
import struct
from pathlib import Path

from ..core import progress
from ..silver_palace import extract as sp_extract
from . import bundled
from .sources import ExtractorError, Log, Model, PathSpec, blender_for, require, shared_writes, write_own
from .wuwa_source import BLENDER, DOTNET, READER, blender_run, find_dotnet, find_reader, runtime_for

INSTALL = PathSpec("silver_palace", "Silver Palace", "dir",
                   "啟動器資料夾或含 SilverPalace/Content/Paks 的遊戲資料夾",
                   install=True, marker="SilverPalace/Content/Paks")
KEYS = PathSpec(
    "silver_palace_keys",
    "Silver Palace AES 金鑰檔",
    "file",
    "含 mainKey 與 dynamicKeys 的 JSON（或點擊貼上金鑰）",
    required=True,
    pasted=True,
    explain=(
        "Silver Palace 的角色封包是加密的，讀取需要你這個用戶端版本的 AES 金鑰"
        "（含 mainKey 與各封包 GUID 對應 dynamicKeys 的 JSON，或 0x 加 64 位十六進位金鑰字串）。"
        "未指定金鑰時，程式會優先使用程式旁有效的 silverpalace-keys.json。\n\n"
        "你可以選擇已有的金鑰檔，或直接貼上金鑰字串／JSON，程式會存成 silver_palace_keys.json。"
        "之後把檔名含 silver 的金鑰檔放在 %LOCALAPPDATA%\\Polylode、程式旁、安裝資料夾、下載、文件或桌面，程式就會自動找到。"
    ),
)
USMAP = PathSpec(
    "silver_palace_usmap",
    "Silver Palace 映射檔（.usmap，選填）",
    "file",
    "選填：UE 5.4 未帶版本屬性的 .usmap 映射檔",
)
SCENES = PathSpec("silver_palace_scenes", "Silver Palace · scene.json", "dir",
                  hint="選填：<folder>/<character>/scene.json")


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _cache_root() -> Path:
    from ..core.paths import derived_root
    return derived_root() / "assets_cache" / "silver_palace"


def _search_places(settings) -> list[Path]:
    from ..core.paths import _platform_user_root, derived_root
    from .blender_files import root
    places = [root(), derived_root(), _platform_user_root()]
    install = settings.install(INSTALL.key)
    if install is not None:
        places += [install, install.parent]
    home = Path.home()
    places += [home / "Downloads", home / "Documents", home / "Desktop"]
    return list(dict.fromkeys(p for p in places if p.is_dir()))


def find_keys(settings) -> Path | None:
    """Find an existing Silver Palace keys JSON (filename containing ``silver``) without picking up WuWa keys."""
    default = bundled.silver_palace_keys()
    if default is not None:
        return default
    found = []
    for place in _search_places(settings):
        try:
            found += [p for p in place.glob("*.json")
                      if "silver" in p.name.casefold() and sp_extract.is_keys_file(p)]
        except OSError:
            continue
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


def find_usmap(settings) -> Path | None:
    """Find an existing ``.usmap`` mappings file in the usual locations (preferring names mentioning ``silver``)."""
    found = []
    for place in _search_places(settings):
        try:
            found += [p for p in place.glob("*.usmap") if sp_extract.is_usmap_file(p)]
        except OSError:
            continue
    if not found:
        return None
    named = [p for p in found if "silver" in p.name.casefold()]
    pool = named or found
    return max(pool, key=lambda p: p.stat().st_mtime)


def _optional_usmap(settings) -> Path | None:
    chosen = settings.tool(USMAP.key)
    if chosen is not None:
        if not sp_extract.is_usmap_file(chosen):
            raise ExtractorError(f"「{USMAP.label}」不是有效的 .usmap 檔：{chosen}")
        return chosen
    return find_usmap(settings)


def _reader(settings, mode: str, output: Path, argument: str | None, log: Log, *,
            keys_override: Path | None = None) -> str:
    try:
        from . import bundled
        reader = require(settings, READER, bundled.wuwa_reader() or find_reader())
        dotnet = require(settings, DOTNET, bundled.dotnet() or find_dotnet())
        runtime_for(reader, dotnet)
        keys = keys_override if keys_override is not None else require(settings, KEYS, find_keys(settings))
        if not sp_extract.is_keys_file(keys):
            raise ExtractorError(f"「{KEYS.label}」格式無效：{keys}")
        usmap = _optional_usmap(settings)
        return sp_extract.run(reader, dotnet, require(settings, INSTALL), keys, output, mode, argument, usmap, log)
    except sp_extract.ReaderError as failure:
        raise ExtractorError(str(failure)) from None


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


def _index_stamp(install: Path, keys: Path, usmap: Path | None) -> dict:
    return {
        "scan_schema": 2,
        "install": str(install),
        "archives": sp_extract.install_stamp(install),
        "keys_sha256": _sha256_file(keys),
        "usmap_sha256": _sha256_file(usmap) if usmap is not None else None,
    }


def _scan_archives(settings, install: Path, keys: Path, log: Log) -> list[Model]:
    usmap = _optional_usmap(settings)
    stamp = _index_stamp(install, keys, usmap)
    root = _cache_root() / "index"
    stamp_path = root / "install.json"
    mount_path = root / "mount.json"
    files_path = root / "files.txt"
    meshes_path = root / "meshes.json"
    cached = (
        stamp_path.is_file()
        and mount_path.is_file()
        and files_path.is_file()
        and meshes_path.is_file()
        and json.loads(stamp_path.read_text(encoding="utf-8")) == stamp
    )
    if not cached:
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True, exist_ok=True)
        progress.report(0, 2, "以 CUE4Parse 掛載 Silver Palace 封存檔")
        _reader(settings, "index", root, None, log, keys_override=keys)
        files = files_path.read_text(encoding="utf-8", errors="replace").splitlines()
        heroes = sp_extract.hero_models(files)
        if heroes:
            candidates = sorted({part["package"] for row in heroes for part in row["parts"]})
        else:
            candidates = sp_extract.candidate_packages(files)
        progress.report(1, 2, "檢查已掛載的角色骨骼網格")
        if candidates:
            listing = root / "candidates.txt"
            listing.write_text("\n".join(candidates) + "\n", encoding="utf-8")
            _reader(settings, "list-meshes", root, str(listing), log, keys_override=keys)
        else:
            meshes_path.write_text(json.dumps({"meshes": [], "errors": []}, indent=2), encoding="utf-8")
        stamp_path.write_text(json.dumps(stamp, indent=2), encoding="utf-8")

    mount = json.loads(mount_path.read_text(encoding="utf-8"))
    mounted_count = len(mount.get("mounted") or [])
    unmounted = mount.get("unmounted") or []
    files = files_path.read_text(encoding="utf-8", errors="replace").splitlines()
    log(f"Silver Palace · CUE4Parse mounted={mounted_count} unmounted={len(unmounted)} files={len(files)}"
        + (f" usmap={Path(mount['usmap']).name}" if mount.get("usmap") else ""))
    locked_hero = [entry for entry in unmounted
                   if "artrescharreshero" in (entry.get("Path") or "").casefold()
                   and (entry.get("Path") or "").casefold().endswith(".utoc")]
    if locked_hero:
        sample = ", ".join(f"{Path(e['Path']).name}={e.get('guid')}" for e in locked_hero[:6])
        log(f"Silver Palace · 尚有 {len(locked_hero)} 個 Hero 封包未解鎖（缺少對應 AES 金鑰）：{sample}")

    mesh_report = json.loads(meshes_path.read_text(encoding="utf-8"))
    errors = mesh_report.get("errors") or []
    if errors:
        log(f"Silver Palace · {len(errors)} 個候選套件無法反序列化（若屬未帶版本屬性，請設定對應版本的 .usmap）："
            f"{errors[0].get('package')} ({errors[0].get('error')})")

    verified = {item["package"].casefold(): item for item in (mesh_report.get("meshes") or [])}
    heroes = sp_extract.hero_models(files)
    models = []
    if heroes:
        for row in heroes:
            kept_parts = [part for part in row["parts"] if part["package"].casefold() in verified]
            if not kept_parts or kept_parts[0]["package"].casefold() != row["parts"][0]["package"].casefold():
                continue
            primary_info = verified[kept_parts[0]["package"].casefold()]
            models.append(Model(
                INSTALL.key,
                row["ident"],
                row["character"],
                row["outfit"],
                detail={
                    "mode": "assembled",
                    "parts": kept_parts,
                    "bones": int(primary_info.get("bones") or 0),
                },
            ))
        log(f"Silver Palace · 掃描到可匯出的角色造型 {len(models)} 個（共驗證 {len(verified)} 個部件網格）")
        return models

    seen_idents: set[str] = set()
    for item in mesh_report.get("meshes") or []:
        package = item["package"]
        mesh_name = item.get("name") or package.rsplit("/", 1)[-1]
        ident = mesh_name
        if ident in seen_idents:
            ident = f"{mesh_name}_{hashlib.sha256(package.encode('utf-8')).hexdigest()[:8]}"
        seen_idents.add(ident)
        character, outfit = sp_extract.character_label(package, mesh_name)
        models.append(Model(
            INSTALL.key,
            ident,
            character,
            outfit,
            detail={"mode": "archive", "package": package, "mesh_name": mesh_name,
                    "bones": int(item.get("bones") or 0)},
        ))
    log(f"Silver Palace · 掃描到可匯出的角色骨骼網格 {len(models)} 個")
    return models


class SilverPalaceSource:
    id = INSTALL.key
    label = "Silver Palace"
    paths = (INSTALL, KEYS, USMAP, SCENES)

    def find_tool(self, key: str, settings) -> Path | None:
        if key == KEYS.key:
            return find_keys(settings)
        if key == USMAP.key:
            return find_usmap(settings)
        return None

    def tool_problem(self, key: str, path: Path) -> str | None:
        if key == KEYS.key and not sp_extract.is_keys_file(path):
            return "這不是有效的金鑰檔：需要含 mainKey（0x 加 64 位十六進位）或 dynamicKeys 的 JSON"
        if key == USMAP.key and not sp_extract.is_usmap_file(path):
            return "這不是有效的 Unreal .usmap 映射檔"
        return None

    def paste_silver_palace_keys(self, text: str) -> Path:
        return sp_extract.paste_keys(text)

    def scan(self, settings, log: Log) -> list[Model]:
        root = require(settings, INSTALL)
        log("Silver Palace · IoStore " + " ".join(f"{k}={v}" for k, v in inventory(root).items()))
        if settings.tool(SCENES.key):
            scenes = require(settings, SCENES)
            models = []
            for path in sorted(scenes.glob("*/scene.json")):
                ident = path.parent.name
                try:
                    _, doc, digest = _scene(scenes, ident)
                except (ExtractorError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                    log(f"{ident}: {exc}")
                    continue
                models.append(Model(self.id, ident, doc["name"], detail={"mode": "scene", "sha256": digest}))
            return models
        keys = settings.tool(KEYS.key) or find_keys(settings)
        if keys is None:
            log("Silver Palace · No AES keys or interchange scenes configured. Encrypted containers are not models.")
            return []
        return _scan_archives(settings, root, keys, log)

    def export(self, model: Model, settings, output: Path, formats: list[str], log: Log) -> list[Path]:
        if model.source != self.id:
            raise ExtractorError(f"Silver Palace: unexpected source {model.source}")
        mode = (model.detail or {}).get("mode")
        if mode in ("archive", "assembled"):
            return self._export_archive(model, settings, output, formats, log)
        if not formats or set(formats) - {"fbx", "glb"}:
            raise ExtractorError("Silver Palace: select GLB or FBX")
        path, doc, digest = _scene(require(settings, SCENES), model.ident)
        if digest != (model.detail or {}).get("sha256"):
            raise ExtractorError("Silver Palace: scene changed, scan again")
        identity = {"game": self.id, "polylode_ident": model.ident, "character": doc["name"],
                    "scene_sha256": digest}
        blender = blender_for(settings, formats, BLENDER)
        return write_own(formats, path, output, model.ident, blender, log, export_shaders=settings.silver_shaders,
                         include_texture_maps=True,
                         sidecar={"identity": identity, "humanoid": {"basis": "interchange scene"}})

    def _export_archive(self, model: Model, settings, output: Path, formats: list[str], log: Log) -> list[Path]:
        if not formats:
            raise ExtractorError("Silver Palace: select at least one export format")
        install = require(settings, INSTALL)
        detail = model.detail or {}
        assembled = detail.get("mode") == "assembled"
        parts = detail.get("parts") or []
        if assembled:
            if not parts:
                raise ExtractorError(f"{model.ident}: missing assembled part list; scan again")
            work_parts = [(part.get("ident") or part["package"].rsplit("/", 1)[-1], part["package"]) for part in parts]
        else:
            package = detail.get("package")
            if not package:
                raise ExtractorError(f"{model.ident}: missing package path; scan again")
            work_parts = [(model.ident, package)]

        blender = blender_for(settings, formats, BLENDER)
        stamp = json.dumps({"install": str(install), "archives": sp_extract.install_stamp(install)})
        sources = _cache_root() / "source"
        sources.mkdir(parents=True, exist_ok=True)
        with shared_writes("silver_palace", log):
            needs_meta = []
            for idx, (part_ident, package) in enumerate(work_parts):
                folder = sources / part_ident
                receipt, dumped_from = folder / "export.json", folder / "install.json"
                progress.report(idx, len(work_parts) + 2, f"以 CUE4Parse 匯出 {part_ident}")
                fresh = (
                    receipt.is_file()
                    and dumped_from.is_file()
                    and dumped_from.read_text(encoding="utf-8") == stamp
                    and all(item.get("Success") for item in json.loads(receipt.read_text(encoding="utf-8")))
                )
                if not fresh:
                    shutil.rmtree(folder, ignore_errors=True)
                    _reader(settings, "mesh", folder, package + ".uasset", log)
                    dumped_from.write_text(stamp, encoding="utf-8")
                    needs_meta.append({"ident": part_ident, "package": package + ".uasset"})
                elif not ((folder / "texture_metadata.json").is_file() and (folder / "source_provenance.json").is_file()):
                    needs_meta.append({"ident": part_ident, "package": package + ".uasset"})
            if needs_meta:
                progress.report(len(work_parts), len(work_parts) + 2, "讀取材質與貼圖色彩空間")
                listing = sources / f"{model.ident}.metadata.json"
                listing.write_text(json.dumps({"models": needs_meta}), encoding="utf-8")
                _reader(settings, "metadata", sources, str(listing), log)

        from ..silver_palace.source_scene import assemble, prepare
        from .identity import silver_palace_statement

        progress.report(len(work_parts) + 1, len(work_parts) + 2, "建立 Polylode 中介場景")
        cases = _cache_root() / "cases"
        case = cases / model.ident
        try:
            if assembled:
                doc_path = assemble(sources, cases, model.ident, parts)
            else:
                doc_path = prepare(sources / model.ident, case, model.ident)
        except ValueError as refusal:
            raise ExtractorError(f"{model.ident} 場景轉換失敗：{refusal}") from None

        written = []
        if "blend" in formats:
            log(f"以 Blender 建 .blend 並讀回 {model.ident}…")
            for number, mode in enumerate(("build", "check")):
                progress.report(number, 2, "以 Blender 建 .blend 並讀回")
                blender_run(blender, mode, case, model.ident)
            written.append(Path(shutil.copy2(case / f"{model.ident}.blend", output / f"{model.ident}.blend")))

        document = json.loads(doc_path.read_text(encoding="utf-8"))
        provenance_root = sources if assembled else (sources / model.ident)
        statement = silver_palace_statement(model, install, provenance_root, document) if "fbx" in formats else None
        return written + write_own(formats, doc_path, output, model.ident, blender, log,
                                   export_shaders=settings.silver_shaders, sidecar=statement, include_texture_maps=True)
