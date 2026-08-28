from pathlib import Path
import ifcopenshell
import ifcopenshell.geom
import trimesh
import numpy as np


IFC_DIR = Path(
    "data/raw/bim/BIMObjectDataset/IFCNetCore/mep/IfcPipeSegment/IFC"
)

PLY_DIR = Path(
    "data/raw/bim/BIMObjectDataset/IFCNetCore/mep/IfcPipeSegment/PLY"
)


def get_ifc_bbox(path):

    model = ifcopenshell.open(path)

    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)

    points = []

    for product in model.by_type("IfcProduct"):

        if not product.Representation:
            continue

        try:
            shape = ifcopenshell.geom.create_shape(
                settings,
                product
            )

            verts = np.array(
                shape.geometry.verts,
                dtype=float
            ).reshape(-1, 3)

            if len(verts):
                points.append(verts)

        except Exception:
            continue

    if not points:
        return None

    points = np.vstack(points)

    return {
        "min": points.min(axis=0),
        "max": points.max(axis=0),
        "size": points.max(axis=0) - points.min(axis=0)
    }


def get_ply_bbox(path):

    mesh = trimesh.load(
        path,
        process=False
    )

    vertices = np.asarray(mesh.vertices)

    return {
        "min": vertices.min(axis=0),
        "max": vertices.max(axis=0),
        "size": vertices.max(axis=0) - vertices.min(axis=0)
    }


def compare(a, b):

    a_size = np.sort(a["size"])
    b_size = np.sort(b["size"])

    ratio = np.divide(
        a_size,
        np.maximum(b_size, 1e-9)
    )

    return ratio


ifc_files = sorted(IFC_DIR.glob("*.ifc"))
ply_files = sorted(PLY_DIR.glob("*.ply"))

print("=" * 70)
print("NIRMAN IFC ↔ PLY GEOMETRY TEST")
print("=" * 70)

print(f"IFC files: {len(ifc_files)}")
print(f"PLY files: {len(ply_files)}")

# Test first 10 possible pairings based on sorted order.

for i in range(min(10, len(ifc_files), len(ply_files))):

    ifc = ifc_files[i]
    ply = ply_files[i]

    print("\n" + "-" * 70)
    print(f"PAIR {i + 1}")
    print(f"IFC: {ifc.name}")
    print(f"PLY: {ply.name}")

    try:

        ifc_bbox = get_ifc_bbox(ifc)
        ply_bbox = get_ply_bbox(ply)

        if ifc_bbox is None:
            print("IFC geometry unavailable")
            continue

        print("IFC size:", ifc_bbox["size"])
        print("PLY size:", ply_bbox["size"])

        ratio = compare(
            ifc_bbox,
            ply_bbox
        )

        print("Dimension ratio:", ratio)

    except Exception as e:

        print("ERROR:", e)