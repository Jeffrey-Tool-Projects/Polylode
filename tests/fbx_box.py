"""A small binary FBX as another tool may write one: a box (0..1, 0..2, 0..3) under a parent node, in FBX 7.4 or
7.5 (64-bit record headers), with any axes in ``GlobalSettings`` and any transform properties on the nodes."""
import struct

import numpy as np

from polylode.interchange import fbx

CORNERS = np.array([[x, y, z] for x in (0, 1) for y in (0, 2) for z in (0, 3)], dtype=float)
FACES = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]


def _record(record, offset: int, wide: bool) -> bytes:
    layout, empty = ("<QQQB", 25) if wide else ("<IIIB", 13)
    props = b"".join(fbx._prop(code, value) for code, value in record.props)
    name = record.name.encode()
    at, body = offset + empty + len(name) + len(props), b""
    for child in record.children:
        encoded = _record(child, at, wide)
        body, at = body + encoded, at + len(encoded)
    if record.children or not record.props:
        body, at = body + b"\x00" * empty, at + empty
    return struct.pack(layout, at, len(record.props), len(props), len(name)) + name + props + body


def write(path, version: int = 7400, up: int = 1, front: int = 2, coord: int = 0, signs=(1, 1, 1), box: dict | None = None,
          parent: dict | None = None):
    """The file at *path*; *box* and *parent* are ``{property: (x, y, z) or an enum's number}`` of the two nodes."""
    records = fbx._header("box")
    settings = next(r for r in records if r.name == "GlobalSettings").children[1]
    for p in settings.children:
        value = {"UpAxis": up, "UpAxisSign": signs[0], "FrontAxis": front, "FrontAxisSign": signs[1],
                 "CoordAxis": coord, "CoordAxisSign": signs[2]}.get(p.props[0][1])
        if value is not None:
            p.props = p.props[:4] + (("I", value),)
    objects = fbx.Rec("Objects")
    mesh = objects.add("Geometry", ("L", 10), fbx._named("Box", "Geometry"), ("S", "Mesh"))
    mesh.add("GeometryVersion", ("I", 124))
    mesh.add("Vertices", ("d", CORNERS))
    mesh.add("PolygonVertexIndex", ("i", [i if n < 3 else ~i for face in FACES for n, i in enumerate(face)]))
    for uid, name, kind, held in ((20, "Box", "Mesh", box), (30, "Parent", "Null", parent)):
        node = objects.add("Model", ("L", uid), fbx._named(name, "Model"), ("S", kind))
        node.add("Version", ("I", 232))
        props = node.add("Properties70")
        for key, value in (held or {}).items():
            if isinstance(value, int):
                fbx._p(props, key, "enum" if key == "RotationOrder" else "bool", "", "", value)
            else:
                fbx._p(props, key, key if key.startswith("Lcl") else "Vector3D", "Vector", "", *value)
    connections = fbx.Rec("Connections")
    for child, above in ((10, 20), (20, 30), (30, 0)):
        connections.add("C", ("S", "OO"), ("L", child), ("L", above))
    out = fbx.MAGIC + struct.pack("<I", version)
    for record in [*records, objects, connections]:
        out += _record(record, len(out), version >= 7500)
    out += b"\x00" * (25 if version >= 7500 else 13)
    path.write_bytes(out + fbx._footer(len(out)))
    return path
