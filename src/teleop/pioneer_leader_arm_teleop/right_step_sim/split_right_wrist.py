from pathlib import Path
import sys
import numpy as np
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from inspect_step import load_document, walk
from extract_meshes import extract

doc, roots = load_document(sys.argv[1])
for path, name, shape, loc, depth, n in walk(roots.Value(1), "1"):
    if depth == 2 and "Wrist Draft:1" in path and name == "COMPOUND":
        exp = TopExp_Explorer(shape.Moved(loc), TopAbs_SOLID)
        i = 0
        while exp.More():
            i += 1
            verts, faces, axes = extract(exp.Current())
            exp.Next()
            if len(verts):
                bounds = np.round([verts.min(axis=0), verts.max(axis=0)], 2).tolist()
                print(i, bounds, len(faces), axes.most_common(7), flush=True)
                np.savez_compressed(Path(__file__).parent / f"right_wrist_solid_{i}.npz", vertices=verts, faces=faces)
        break
else:
    raise RuntimeError("Right wrist bracket compound was not found.")

