from pathlib import Path
import hashlib
import re
import json
import psycopg2


# ============================================================
# NIRMAN BIM ASSET IMPORTER
# ============================================================

DATABASE = {
    "dbname": "nirman",
    "user": "reddyamar",
    "host": "localhost",
    "port": 5432,
}

ROOTS = [
    Path("data/raw/bim/IFC_extracted_elements_dataset_part_2"),
    Path("data/raw/bim/IFC_extracted_elements_dataset_part_3"),
]


def sha256_file(path, chunk_size=1024 * 1024):
    """
    Calculate SHA-256 without loading the entire file into RAM.
    """

    sha256 = hashlib.sha256()

    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            sha256.update(chunk)

    return sha256.hexdigest()


def parse_metadata(path):
    """
    Extract BIM metadata from the header of an OBJ-style
    IFC element file.
    """

    metadata = {}

    with open(path, "r", encoding="utf-8", errors="ignore") as f:

        for line in f:

            line = line.strip()

            if line.startswith("# Source file:"):
                metadata["source_file"] = line.split(":", 1)[1].strip().strip("'")

            elif line.startswith("# GlobalId:"):
                metadata["global_id"] = line.split(":", 1)[1].strip().strip("'")

            elif line.startswith("# entity:"):
                metadata["ifc_class"] = line.split(":", 1)[1].strip().strip("'")

            elif line.startswith("# Name:"):
                metadata["object_name"] = line.split(":", 1)[1].strip()

            elif line.startswith("# ObjectType:"):
                metadata["object_type"] = line.split(":", 1)[1].strip()

            elif line.startswith("# location:"):
                value = line.split(":", 1)[1].strip()

                try:
                    coords = json.loads(value.replace("'", '"'))

                    if len(coords) >= 3:
                        metadata["x"] = float(coords[0])
                        metadata["y"] = float(coords[1])
                        metadata["z"] = float(coords[2])

                except Exception:
                    pass

            elif line.startswith("# rotation:"):
                value = line.split(":", 1)[1].strip()

                try:
                    metadata["rotation"] = json.loads(
                        value.replace("'", '"')
                    )
                except Exception:
                    pass

            # Header ends when geometry starts
            elif line.startswith("v ") or line.startswith("o "):
                break

    return metadata


def count_geometry(path):
    """
    Count vertices and faces without loading geometry into memory.
    """

    vertex_count = 0
    face_count = 0

    with open(path, "r", encoding="utf-8", errors="ignore") as f:

        for line in f:

            if line.startswith("v "):
                vertex_count += 1

            elif line.startswith("f "):
                face_count += 1

    return vertex_count, face_count


def get_dataset_id(cursor, dataset_name):
    """
    Find the PostgreSQL dataset ID.
    """

    cursor.execute(
        """
        SELECT dataset_id
        FROM datasets
        WHERE name = %s
        LIMIT 1;
        """,
        (dataset_name,),
    )

    result = cursor.fetchone()

    if result:
        return result[0]

    return None


def import_file(cursor, path, dataset_id):

    print(f"Processing: {path}")

    metadata = parse_metadata(path)

    vertex_count, face_count = count_geometry(path)

    file_size = path.stat().st_size

    checksum = sha256_file(path)

    cursor.execute(
        """
        INSERT INTO data_assets (
            dataset_id,
            file_path,
            file_type,
            modality,
            file_size,
            sha256,
            vertex_count,
            face_count,
            ifc_class,
            global_id,
            object_name,
            object_type,
            x,
            y,
            z,
            metadata
        )
        VALUES (
            %s, %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s, %s,
            %s, %s, %s, %s
        )
        ON CONFLICT (file_path)
        DO NOTHING;
        """,
        (
            dataset_id,
            str(path),
            path.suffix.lower() or "extensionless",
            "3d_bim",
            file_size,
            checksum,
            vertex_count,
            face_count,
            metadata.get("ifc_class"),
            metadata.get("global_id"),
            metadata.get("object_name"),
            metadata.get("object_type"),
            metadata.get("x"),
            metadata.get("y"),
            metadata.get("z"),
            json.dumps(metadata),
        ),
    )


def main():

    print("=" * 70)
    print("NIRMAN BIM ASSET IMPORTER")
    print("=" * 70)

    connection = psycopg2.connect(**DATABASE)

    cursor = connection.cursor()

    # Find the appropriate dataset IDs
    dataset_ids = {}

    for root in ROOTS:

        dataset_name = root.name

        dataset_id = get_dataset_id(cursor, dataset_name)

        if dataset_id is None:

            print(
                f"WARNING: Dataset '{dataset_name}' "
                f"does not exist in PostgreSQL."
            )

        else:

            dataset_ids[root] = dataset_id

    # --------------------------------------------------------
    # SAFE TEST: ONLY FIRST 10 FILES
    # --------------------------------------------------------

    test_files = []

    for root in ROOTS:

        if root.exists():

            files = [
                p for p in root.iterdir()
                if p.is_file()
                and (
                    p.suffix.lower() == ".obj"
                    or p.suffix == ""
                )
            ]

            test_files.extend(
                [(p, dataset_ids.get(root)) for p in files[:5]]
            )

    print()
    print(f"TEST FILES: {len(test_files)}")
    print()

    for path, dataset_id in test_files:

        if dataset_id is None:
            print(f"Skipping {path} — dataset ID missing.")
            continue

        import_file(
            cursor,
            path,
            dataset_id
        )

    connection.commit()

    cursor.close()
    connection.close()

    print()
    print("=" * 70)
    print("TEST IMPORT COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()