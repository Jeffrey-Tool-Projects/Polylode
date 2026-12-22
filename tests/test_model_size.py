"""The box the viewer frames an FBX of another tool by (``preview.fbx_bounds``, ``preview.qml``'s ``sizing``)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

import fbx_box
from polylode.extractor.preview import fbx_bounds

PLAIN = ((0, 0, 0), (1, 2, 3))


def test_a_file_with_our_axes_is_measured_from_its_own_data(tmp_path):
    assert fbx_bounds(fbx_box.write(tmp_path / "plain.fbx")) == PLAIN
    moved = fbx_box.write(tmp_path / "moved.fbx", box={"Lcl Translation": (5, 0, 0), "PreRotation": (0, 0, 0),
                                                       "GeometricScaling": (1, 1, 1)})
    assert fbx_bounds(moved) == ((5, 0, 0), (6, 2, 3))


@pytest.mark.parametrize("file", [
    {"version": 7500}, {"up": 2, "front": 1, "signs": (1, -1, 1)}, {"box": {"PreRotation": (-90, 0, 0)}},
    {"box": {"ScalingPivot": (1, 2, 3)}}, {"box": {"GeometricScaling": (1, 2, 1)}}, {"box": {"RotationOrder": 5}}])
def test_a_file_qt_places_by_other_rules_is_left_to_the_view(tmp_path, file):
    assert fbx_bounds(fbx_box.write(tmp_path / "other.fbx", **file)) is None


SHOW = """
import json, os, sys
from pathlib import Path
from PySide6.QtWidgets import QApplication
from polylode.extractor import preview
preview.use_opengl()
app = QApplication([])
view = preview.Offscreen(64, 64)
if view.failure:
    print("SKIP", view.failure, flush=True)
    os._exit(0)
state = view.load(Path(sys.argv[1]))
box = [view.root.property(name) for name in ("low", "high")]
print("BOX", json.dumps([state, *[[round(c, 3) for c in (v.x(), v.y(), v.z())] for v in box]]), flush=True)
os._exit(0)
"""


@pytest.mark.parametrize("file, low, high", [
    ({"version": 7500}, [0, 0, 0], [1, 2, 3]),
    ({"up": 2, "front": 1, "signs": (1, -1, 1)}, [0, 0, -2], [1, 3, 0]),       # Z up: stood up by Qt
    ({"box": {"RotationActive": 1, "RotationPivot": (1, 2, 3), "Lcl Rotation": (0, 0, 180)}}, [1, 2, 0], [2, 4, 3])])
def test_the_view_measures_what_was_drawn_when_the_file_was_not_measured(tmp_path, file, low, high):
    path = fbx_box.write(tmp_path / "box.fbx", **file)
    said = subprocess.run([sys.executable, "-c", SHOW, str(path)], cwd=Path(__file__).resolve().parents[1],
                          capture_output=True, text=True, timeout=120).stdout
    if "BOX" not in said:
        pytest.skip(f"no off-screen OpenGL here: {said.strip()}")
    assert json.loads(said.split("BOX", 1)[1]) == ["ready", low, high]
