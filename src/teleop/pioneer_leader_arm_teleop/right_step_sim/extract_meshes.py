from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GeomAbs import GeomAbs_Cylinder
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS

from inspect_step import load_document, walk


def point(p):
    return [p.X(), p.Y(), p.Z()]


def transform_info(location):
    tr = location.Transformation()
    return [[round(tr.Value(i, j), 6) for j in range(1, 5)] for i in range(1, 4)]


def extract(shape):
    BRepMesh_IncrementalMesh(shape, .65, False, .32, True)
    verts, faces = [], []
    axes = Counter()
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        face = TopoDS.Face_s(ex.Current())
        ex.Next()
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None:
            continue
        tr = loc.Transformation()
        offset = len(verts)
        verts.extend(point(tri.Node(i).Transformed(tr)) for i in range(1, tri.NbNodes()+1))
        rev = face.Orientation() == TopAbs_REVERSED
        for i in range(1, tri.NbTriangles()+1):
            a, b, c = tri.Triangle(i).Get()
            faces.append((offset+a-1, offset+c-1, offset+b-1) if rev else (offset+a-1, offset+b-1, offset+c-1))
        surface = BRepAdaptor_Surface(face)
        if surface.GetType() == GeomAbs_Cylinder:
            cylinder = surface.Cylinder()
            radius = float(cylinder.Radius())
            if radius > 17:
                axis = np.asarray(point(cylinder.Axis().Direction()))
                anchor = np.asarray(point(cylinder.Location()))
                direction = axis * (-1 if axis[np.argmax(abs(axis))] < 0 else 1)
                center = anchor - (anchor @ axis) * axis
                key = tuple(np.round([radius, *direction, *center], 2))
                axes[key] += 1
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32), axes


if __name__ == "__main__":
    target = Path(__file__).resolve().parent
    print("Reading STEP assembly", flush=True)
    document, roots = load_document(sys.argv[1])
    print("Imported STEP into OpenCascade", flush=True)
    groups = {}
    for path, name, shape, loc, depth, n in walk(roots.Value(1), "1"):
        if depth <= 3 and (depth <= 2 or "Wrist Draft" in path):
            print(f"depth {depth}: {path} :: {name}", flush=True)
        if depth == 2 and ("1031 arms" in path):
            key = f"arm_{path.split('/')[-2].rsplit('[', 1)[-1].rstrip(']')}"
            groups[key] = (path, name, shape, loc)
        if depth == 2 and "Wrist Draft" in path:
            ancestor = path.split("/")[-2]
            side = "mirror" if "Mirror" in ancestor else "original"
            key = f"wrist_{side}_{ancestor.rsplit('[', 1)[-1].rstrip(']')}"
            groups[key] = (path, name, shape, loc)
        if depth == 3 and "Wrist Draft" in path and "Gripper" in path:
            ancestor = path.split("/")[-3]
            side = "mirror" if "Mirror" in ancestor else "original"
            key = f"grip_{side}_{path.split('/')[-2].rsplit('[', 1)[-1].rstrip(']')}"
            groups[key] = (path, name, shape, loc)
    if len(groups) < 20:
        raise RuntimeError(f"Unexpected assembly groups: {list(groups)}")
    meta = {}
    for key, (path, name, shape, loc) in groups.items():
        if key.startswith("wrist_") and "Gripper" in name:
            continue
        vertices, faces, axes = extract(shape.Moved(loc))
        if not len(faces):
            print(f"Skipping {key}: no faces", flush=True)
            continue
        np.savez_compressed(target / f"{key}.npz", vertices=vertices, faces=faces)
        entry = {
            "path": path, "name": name, "transform": transform_info(loc),
            "bounds": np.round([vertices.min(axis=0), vertices.max(axis=0)], 2).tolist(),
            "triangles": len(faces), "cylinders": [[*a, n] for a, n in axes.most_common()],
        }
        meta[key] = entry
        (target / "meshes.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"{key}: {name}, {entry['bounds']}, {len(faces)} tris", flush=True)

