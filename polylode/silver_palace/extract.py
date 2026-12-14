"""Run the shared CUE4Parse reader (``tools/wuwa_cli``) on a Silver Palace install with user-supplied keys.

The reader mounts ``<install>/SilverPalace`` (``Content/Paks``, ``Saved/Paks``, ``Saved/PersistentDownloadDir/Paks``)
using ``EGame.GAME_SilverPalace`` (UE 5.4, Silver Palace custom AES / BLAKE3 decryption) and an optional ``.usmap``
mappings file.  Keys are never bundled: the user supplies their own JSON file or pastes a key string.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

#: archive files mounted under ``<install>/SilverPalace``
ARCHIVES = (".pak", ".sig", ".utoc", ".ucas")
#: maximum size of a keys JSON file we will inspect during auto-discovery
KEYS_MOST = 512 * 1024
#: magic bytes at the start of an Unreal ``.usmap`` file (``0x30C4`` little-endian)
USMAP_MAGIC = b"\xc4\x30"

_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")
_GUID32 = re.compile(r"^[0-9a-fA-F]{32}$")
_CHARACTER_DIRS = ("artrescharres", "charres", "character", "hero", "role", "avatar", "player")
_SKIP_PREFIXES = (
    "t_", "tx_", "tex_", "m_", "mi_", "mf_", "mpc_", "abp_", "am_", "as_", "an_", "anim_",
    "bp_", "pa_", "phys_", "ns_", "niagara_", "fx_", "vfx_", "dt_", "ct_", "curve_", "ik_",
    "rtg_", "cr_", "pose_", "bs_", "ao_", "sb_", "sw_", "w_", "cam_", "seq_", "ls_", "audio_",
    "sfx_", "vo_", "ui_", "icon_", "img_", "mat_", "sm_",
)
_SKIP_SUFFIXES = (
    "_skeleton", "_skel", "_physicsasset", "_physics", "_phys", "_anim", "_animbp", "_abp",
    "_montage", "_mat", "_material", "_mi", "_tex", "_texture", "_ikrig", "_retarget",
    "_curve", "_table", "_dt", "_fx", "_vfx", "_collision", "_col", "_shadow", "_proxy",
    "_physics_rendering", "_physics_shadow", "_pa",
)
_HERO_COMBAT_RE = re.compile(
    r"^SilverPalace/Content/ArtRes/CharRes/Hero/([^/]+)/([^/]+)/Role/Meshes/Combat/(SK_[^/]+)\.uasset$",
    re.IGNORECASE,
)


def _part_slot(stem: str) -> tuple[str, int, str | None]:
    """Classify a Silver Palace Hero Combat skeletal mesh stem into ``(slot, priority, state_tag)``.

    Standard Hero Combat parts follow ``SK_<Hero><Outfit>_C_<Part><NN>`` or
    ``SK_<Hero><Outfit>_C_<State>_Body<NN>``.
    """
    low = stem.lower()
    state_match = re.search(r"_c_(state\d+)_body(\d+)$", low)
    if state_match:
        return "state_body", int(state_match.group(2)), state_match.group(1).capitalize()
    part_match = re.search(r"_c_(body|face|hair|hat|fur)(\d+)$", low)
    if part_match:
        return part_match.group(1), int(part_match.group(2)), None
    return "extra", 99, None


def hero_models(files: list[str]) -> list[dict]:
    """Group Silver Palace Hero Combat skeletal mesh packages into complete assembled character outfits.

    Each playable Hero outfit under ``ArtRes/CharRes/Hero/<Hero>/<Outfit>/Role/Meshes/Combat/`` stores its
    body, face, hair, and hat/accessory meshes on a shared UE5 Mannequin skeleton (exact or leader-pose subset).
    Returns deterministic assembly records sorted by ``(character, outfit, ident)``.
    """
    grouped: dict[tuple[str, str], dict[str, str]] = {}
    for raw in files:
        path = raw.replace("\\", "/").strip()
        match = _HERO_COMBAT_RE.match(path)
        if not match:
            continue
        hero, outfit, stem = match.groups()
        low = stem.lower()
        if any(low.endswith(suffix) for suffix in _SKIP_SUFFIXES):
            continue
        package = path[:-len(".uasset")]
        bucket = grouped.setdefault((hero, outfit), {})
        bucket.setdefault(package.casefold(), package)

    models: list[dict] = []
    for (hero, outfit), by_key in sorted(grouped.items(), key=lambda item: (item[0][0].casefold(), item[0][1].casefold())):
        packages = sorted(by_key.values(), key=str.casefold)
        bodies: list[tuple[int, str]] = []
        state_bodies: list[tuple[str, int, str]] = []
        companions: list[tuple[str, int, str]] = []
        for package in packages:
            stem = package.rsplit("/", 1)[-1]
            slot, number, state = _part_slot(stem)
            if slot == "body":
                bodies.append((number, package))
            elif slot == "state_body" and state is not None:
                state_bodies.append((state, number, package))
            else:
                companions.append((slot, number, package))
        if not bodies:
            continue
        bodies.sort()
        primary = bodies[0][1]

        slot_order = {"face": 0, "hair": 1, "hat": 2, "fur": 3, "extra": 4}
        companions.sort(key=lambda item: (slot_order.get(item[0], 9), item[1], item[2].casefold()))
        seen_slots: set[str] = set()
        companion_parts: list[dict] = []
        for slot, number, package in companions:
            part_ident = package.rsplit("/", 1)[-1]
            # Secondary hairstyles (e.g. Hair02 alongside Hair01) are kept hidden so they do not overlap Hair01.
            hidden = slot in ("face", "hair") and slot in seen_slots
            seen_slots.add(slot)
            companion_parts.append({"package": package, "ident": part_ident, "slot": slot, "hidden": hidden})

        base_ident = f"{hero}{outfit}"
        models.append({
            "ident": base_ident,
            "character": hero,
            "outfit": outfit,
            "parts": [{"package": primary, "ident": primary.rsplit("/", 1)[-1], "slot": "body", "hidden": False},
                      *companion_parts],
        })
        for state, _number, state_pkg in sorted(state_bodies):
            models.append({
                "ident": f"{base_ident}_{state}",
                "character": hero,
                "outfit": f"{outfit} ({state})",
                "parts": [{"package": state_pkg, "ident": state_pkg.rsplit("/", 1)[-1], "slot": "body", "hidden": False},
                          *companion_parts],
            })
    return models


class ReaderError(RuntimeError):
    """The CUE4Parse reader failed; its message carries the reader's output."""


def _hex_digits(value: object, length: int) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if text.lower().startswith("0x"):
        text = text[2:]
    if length == 32:
        text = text.replace("-", "")
    pattern = _HEX64 if length == 64 else _GUID32
    return text.upper() if pattern.fullmatch(text) else None


def normalize_keys(data: object) -> dict:
    """Validate and normalize a Silver Palace AES keys object (``mainKey`` and/or ``dynamicKeys``)."""
    if not isinstance(data, dict):
        raise ValueError("金鑰檔必須是 JSON 物件（含 mainKey 與 dynamicKeys）")
    raw_dynamic = data.get("dynamicKeys", [])
    if not isinstance(raw_dynamic, list):
        raise ValueError("金鑰檔的 dynamicKeys 必須是陣列")
    main_raw = data.get("mainKey")
    main_hex = None
    if main_raw not in (None, ""):
        main_hex = _hex_digits(main_raw, 64)
        if main_hex is None:
            raise ValueError("mainKey 要是 0x 加 64 位十六進位數字")
    dynamic = []
    seen: dict[str, str] = {}
    for entry in raw_dynamic:
        if not isinstance(entry, dict):
            raise ValueError("dynamicKeys 每一項都要是含 guid 與 key 的物件")
        guid = _hex_digits(entry.get("guid"), 32)
        key = _hex_digits(entry.get("key"), 64)
        if guid is None or key is None:
            raise ValueError("dynamicKeys 的 guid（32 位十六進位）或 key（64 位十六進位）格式無效")
        if guid in seen and seen[guid] != key:
            raise ValueError(f"dynamicKeys 內同一個 GUID 重複但金鑰不同：{guid}")
        if guid not in seen:
            seen[guid] = key
            dynamic.append({"guid": guid, "key": "0x" + key})
    if main_hex is None and not dynamic:
        raise ValueError("金鑰檔至少要有有效的 mainKey 或 dynamicKeys")
    return {"mainKey": ("0x" + main_hex) if main_hex is not None else ("0x" + "00" * 32), "dynamicKeys": dynamic}


def is_keys_file(path: Path) -> bool:
    """Whether *path* is a valid AES keys JSON file."""
    try:
        if not path.is_file() or path.stat().st_size > KEYS_MOST:
            return False
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        normalize_keys(data)
        return True
    except (OSError, ValueError, UnicodeDecodeError):
        return False


def keys_from_text(text: str) -> dict:
    """Parse pasted key text: either a full JSON object or a bare 64-hex AES key (optional ``0x``)."""
    text = text.strip()
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except ValueError:
            raise ValueError("貼上的 JSON 讀不出來") from None
        return normalize_keys(data)
    return normalize_keys({"mainKey": text, "dynamicKeys": []})


def paste_keys(text: str) -> Path:
    """Write pasted key text into ``%LOCALAPPDATA%/Polylode/silver_palace_keys.json``."""
    from ..core.paths import _platform_user_root
    data = keys_from_text(text)
    path = _platform_user_root() / "silver_palace_keys.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def is_usmap_file(path: Path) -> bool:
    """Whether *path* looks like an Unreal ``.usmap`` mappings file."""
    try:
        if not path.is_file() or path.suffix.lower() != ".usmap":
            return False
        with path.open("rb") as stream:
            return stream.read(2) == USMAP_MAGIC
    except OSError:
        return False


def install_stamp(install: Path) -> list:
    """Count, total size and newest mtime of archive files under ``<install>/SilverPalace``."""
    root = Path(install) / "SilverPalace"
    if not root.is_dir():
        return [0, 0, 0]
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in ARCHIVES]
    return [len(files), sum(p.stat().st_size for p in files), max((p.stat().st_mtime_ns for p in files), default=0)]


def install_version(install: Path) -> dict:
    """Read ``SilverPalace/Content/Paks/version.txt`` when present."""
    path = Path(install) / "SilverPalace" / "Content" / "Paks" / "version.txt"
    if not path.is_file():
        return {"source": None, "version": None}
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    version = text.split(":", 1)[1].strip() if ":" in text else text
    return {"source": "SilverPalace/Content/Paks/version.txt", "version": version or None}


def command(reader: Path, dotnet: Path, install: Path, keys: Path, output: Path, mode: str,
            argument: str | None = None, usmap: Path | None = None) -> list[str]:
    """Command line for the shared CUE4Parse reader in Silver Palace mode."""
    program = [str(reader)] if reader.suffix.lower() == ".exe" else [str(dotnet / "dotnet.exe"), str(reader)]
    flags = ["--game", "silver_palace"]
    if usmap is not None:
        flags += ["--usmap", str(usmap)]
    return [*program, *flags, str(install), str(keys), str(output), mode,
            *([argument] if argument is not None else [])]


def run(reader: Path, dotnet: Path, install: Path, keys: Path, output: Path, mode: str,
        argument: str | None = None, usmap: Path | None = None, log=print) -> str:
    """Run one CUE4Parse reader mode for Silver Palace."""
    environment = dict(os.environ, DOTNET_ROOT=str(dotnet), DOTNET_CLI_TELEMETRY_OPTOUT="1",
                       DOTNET_PROCESSOR_COUNT=os.environ.get("DOTNET_PROCESSOR_COUNT", "6"))
    output.mkdir(parents=True, exist_ok=True)
    from ..core.paths import derived_root
    workdir = derived_root() / "assets_cache" / "silver_palace" / "reader_runtime"
    workdir.mkdir(parents=True, exist_ok=True)
    log(f"讀取 Silver Palace 遊戲檔案（{mode}）…")
    line = command(reader, dotnet, install, keys, output, mode, argument, usmap)
    try:
        done = subprocess.run(line, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
                              env=environment, cwd=workdir, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError as failure:
        raise ReaderError(f"無法啟動讀取器 {line[0]}：{failure.strerror or failure}") from None
    if done.returncode != 0:
        raise ReaderError(f"讀取器 {mode} exit {done.returncode}：{(done.stdout + done.stderr)[-1500:]}")
    return done.stdout


def candidate_packages(files: list[str]) -> list[str]:
    """Select mounted character ``.uasset`` packages likely to hold skeletal meshes (verified by ``list-meshes``)."""
    out = []
    seen = set()
    for raw in files:
        path = raw.replace("\\", "/").strip()
        low = path.lower()
        if not low.endswith(".uasset"):
            continue
        parts = [segment for segment in low.split("/") if segment]
        if not any(any(marker in segment for marker in _CHARACTER_DIRS) for segment in parts[:-1]):
            continue
        stem = parts[-1][:-len(".uasset")]
        if any(stem.startswith(prefix) for prefix in _SKIP_PREFIXES):
            continue
        if any(stem.endswith(suffix) for suffix in _SKIP_SUFFIXES):
            continue
        if any(token in parts[:-1] for token in ("animation", "animations", "anim", "material", "materials",
                                                 "texture", "textures", "vfx", "fx", "effect", "audio", "blueprint")):
            continue
        package = path[:-len(".uasset")]
        key = package.casefold()
        if key not in seen:
            seen.add(key)
            out.append(package)
    return sorted(out)


def character_label(package: str, mesh_name: str) -> tuple[str, str]:
    """Derive ``(character, outfit)`` labels from the package's folder structure without inventing translations."""
    parts = [p for p in package.replace("\\", "/").split("/") if p]
    folders = parts[:-1]
    name = mesh_name or (parts[-1] if parts else package)
    # Pick the directory directly after the deepest category marker (e.g. CharRes/Hero/<Name>/Mesh/...).
    markers = ("hero", "npc", "boss", "mob", "character", "characters", "charres", "role", "roles")
    for index in range(len(folders) - 1, -1, -1):
        if folders[index].lower() in markers and index + 1 < len(folders):
            character = folders[index + 1]
            rest = [p for p in folders[index + 2:] if p.lower() not in ("mesh", "meshes", "model", "models")]
            outfit = " / ".join(rest) if rest else (name if name.lower() != character.lower() else "")
            return character, outfit
    character = folders[-1] if folders else name
    outfit = name if name.lower() != character.lower() else ""
    return character, outfit
