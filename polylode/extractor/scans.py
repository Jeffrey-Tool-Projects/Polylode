"""The last scan of each source, kept beside the settings: the window lists it at its next start instead of asking for
the scan again (a first scan of some installs takes minutes).

It is only what was listed.  A list made from other paths, or by another build of the packaged program (what a
model's ``detail`` holds is the source's own), is not shown."""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from ..core.paths import frozen, write_json_atomic
from . import settings as S
from .sources import Model

#: raised when what a kept list holds changes
VERSION = 1


def _file(source) -> Path:
    return S.SETTINGS.parent / "scans" / f"{source.id}.json"


def _made_with(source, settings: S.Settings) -> dict:
    from .jobs import program
    paths = {spec.key: (settings.installs if spec.install else settings.tools).get(spec.key, "") for spec in source.paths}
    return {"version": VERSION, "paths": paths, "program": program().stat().st_mtime_ns if frozen() else 0}


def keep(source, settings: S.Settings, models: list[Model]) -> None:
    path = _file(source)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(path, {**_made_with(source, settings), "when": time.time(),
                                 "models": [asdict(model) for model in models]}, indent=None)
    except OSError:
        pass                                    # not kept: the next start asks for a scan, as without it


def kept(source, settings: S.Settings) -> tuple[list[Model], float] | None:
    """The models last listed and when, or None when there are none that still apply."""
    try:
        data = json.loads(_file(source).read_text(encoding="utf-8"))
        if {key: data[key] for key in ("version", "paths", "program")} != _made_with(source, settings):
            return None
        models = [Model(**row) for row in data["models"]]
        return (models, float(data["when"])) if models else None
    except (OSError, ValueError, KeyError, TypeError):
        return None
