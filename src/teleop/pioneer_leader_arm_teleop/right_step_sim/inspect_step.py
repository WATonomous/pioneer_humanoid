from pathlib import Path
import json
import sys
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label, TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.TopLoc import TopLoc_Location
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ShapeTool as ST


def load_document(source):
    doc = TDocStd_Document(TCollection_ExtendedString("cad"))
    reader = STEPCAFControl_Reader()
    if reader.ReadFile(str(source)) != IFSelect_RetDone or not reader.Transfer(doc):
        raise RuntimeError(f"could not load {source}")
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    roots = TDF_LabelSequence()
    tool.GetFreeShapes(roots)
    return doc, roots


def label_name(label):
    name = TDataStd_Name()
    return name.Get().ToExtString() if label.FindAttribute(TDataStd_Name.GetID_s(), name) else ""


def walk(label, prefix="", loc=None, depth=0):
    loc = TopLoc_Location() if loc is None else loc
    occurrence = label_name(label)
    ref = TDF_Label()
    if ST.GetReferredShape_s(label, ref):
        loc = loc.Multiplied(ST.GetLocation_s(label))
        label = ref
    name = label_name(label)
    components = TDF_LabelSequence()
    ST.GetComponents_s(label, components)
    path = f"{prefix}/{occurrence if occurrence and not occurrence.startswith('=>') else name}"
    yield (path, name, ST.GetShape_s(label), loc, depth, components.Length())
    for i in range(1, components.Length() + 1):
        yield from walk(components.Value(i), f"{path}[{i}]", loc, depth + 1)


def bounds(shape, loc):
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape.Moved(loc), box, False, False)
    return [round(x, 2) for x in box.Get()] if not box.IsVoid() else []


if __name__ == "__main__":
    doc, roots = load_document(sys.argv[1])
    data = []
    for i in range(1, roots.Length() + 1):
        for path, name, shape, loc, depth, n in walk(roots.Value(i), str(i)):
            data.append((path, name, depth, n, bounds(shape, loc)))
    Path(__file__).with_name("assembly_tree.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    for path, name, depth, n, bound in data:
        if n or depth <= 1:
            print(depth, n, path, name, bound)

