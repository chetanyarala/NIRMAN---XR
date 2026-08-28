from pathlib import Path
import hashlib
import re
import json
import psycopg2


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path("data/raw/bim/BIMObjectDataset")

DB_CONFIG = {
    "dbname": "nirman",
    "user": "reddyamar",
    "host": "localhost",
    "port": 5432,
}

# Process database writes in batches.
COMMIT_EVERY = 100


# ============================================================
# DATABASE
# ============================================================

def get_connection():
    return psycopg2.connect(**DB_CONFIG)


# ============================================================
# FILE UTILITIES
# ============================================================

def sha256_file(path, chunk_size=1024 * 1024):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def get_file_size(path):
    return path.stat().st_size


# ============================================================
# DATASET
# ============================================================

def get_dataset_id(conn):

    with conn.cursor() as cur:

        cur.execute(
            """
            SELECT dataset_id
            FROM datasets
            WHERE name = %s
            ORDER BY dataset_id
            LIMIT 1
            """,
            ("BIMObjectDataset",)
        )

        row = cur.fetchone()

        if row:
            return row[0]

        cur.execute(
            """
            INSERT INTO datasets
            (
                name,
                source,
                modality,
                task,
                description
            )
            VALUES
            (%s, %s, %s, %s, %s)
            RETURNING dataset_id
            """,
            (
                "BIMObjectDataset",
                "BIMObjectDataset",
                "IFC + PLY + PNG",
                "Multimodal BIM representation learning",
                "Multimodal BIM dataset containing IFC semantics, PLY geometry and rendered PNG views."
            )
        )

        dataset_id = cur.fetchone()[0]

    conn.commit()

    return dataset_id


# ============================================================
# ASSET
# ============================================================

def insert_asset(
    conn,
    dataset_id,
    path,
    file_type,
    modality,
    ifc_class=None,
    metadata=None,
):

    path = Path(path)

    with conn.cursor() as cur:

        cur.execute(
            """
            SELECT asset_id
            FROM data_assets
            WHERE file_path = %s
            """,
            (str(path),)
        )

        row = cur.fetchone()

        if row:
            return row[0]

        sha = sha256_file(path)

        metadata_json = None

        if metadata is not None:
            metadata_json = json.dumps(metadata)

        cur.execute(
            """
            INSERT INTO data_assets
            (
                dataset_id,
                file_path,
                file_type,
                modality,
                file_size,
                sha256,
                ifc_class,
                metadata
            )
            VALUES
            (%s,%s,%s,%s,%s,%s,%s,%s)
            RETURNING asset_id
            """,
            (
                dataset_id,
                str(path),
                file_type,
                modality,
                get_file_size(path),
                sha,
                ifc_class,
                metadata_json,
            )
        )

        return cur.fetchone()[0]


# ============================================================
# IFC CLASS
# ============================================================

def extract_ifc_class(category):

    if category.startswith("Ifc"):
        return category.split("_")[0]

    return None


# ============================================================
# MULTIMODAL GROUP
# ============================================================

def create_group(
    conn,
    dataset_id,
    category,
    object_hash,
    ifc_asset_id,
    ply_asset_id,
):

    with conn.cursor() as cur:

        cur.execute(
            """
            INSERT INTO bim_multimodal_groups
            (
                dataset_id,
                category,
                object_hash,
                ifc_asset_id,
                ply_asset_id
            )
            VALUES
            (%s,%s,%s,%s,%s)

            ON CONFLICT(dataset_id, object_hash)
            DO UPDATE SET
                ifc_asset_id = EXCLUDED.ifc_asset_id,
                ply_asset_id = EXCLUDED.ply_asset_id

            RETURNING group_id
            """,
            (
                dataset_id,
                category,
                object_hash,
                ifc_asset_id,
                ply_asset_id,
            )
        )

        return cur.fetchone()[0]


# ============================================================
# PNG VIEWS
# ============================================================

def get_png_files(png_dir, object_hash):

    if not png_dir.exists():
        return []

    pattern = re.compile(
        rf"^{re.escape(object_hash)}\.(\d+)\.png$"
    )

    files = []

    for path in png_dir.glob(
        f"{object_hash}.*.png"
    ):

        match = pattern.match(path.name)

        if not match:
            continue

        view_index = int(match.group(1))

        files.append(
            (view_index, path)
        )

    files.sort()

    return files


def add_png_views(
    conn,
    dataset_id,
    group_id,
    png_dir,
    object_hash,
):

    files = get_png_files(
        png_dir,
        object_hash
    )

    inserted = 0

    for view_index, path in files:

        image_asset_id = insert_asset(
            conn=conn,
            dataset_id=dataset_id,
            path=path,
            file_type=".png",
            modality="image",
            metadata={
                "view_index": view_index,
                "object_hash": object_hash,
            },
        )

        with conn.cursor() as cur:

            cur.execute(
                """
                INSERT INTO bim_views
                (
                    group_id,
                    image_asset_id,
                    view_index
                )
                VALUES
                (%s,%s,%s)

                ON CONFLICT(group_id, view_index)
                DO UPDATE SET
                    image_asset_id = EXCLUDED.image_asset_id
                """,
                (
                    group_id,
                    image_asset_id,
                    view_index,
                )
            )

        inserted += 1

    return inserted


# ============================================================
# CATEGORY
# ============================================================

def process_category(
    conn,
    dataset_id,
    category_dir,
):

    category_dir = Path(category_dir)

    category = category_dir.name

    ifc_dir = category_dir / "IFC"
    ply_dir = category_dir / "PLY"
    png_dir = category_dir / "PNG"

    if not ifc_dir.exists():
        return 0, 0

    if not ply_dir.exists():
        return 0, 0

    if not png_dir.exists():
        return 0, 0

    ifc_files = {
        p.stem: p
        for p in ifc_dir.glob("*.ifc")
    }

    ply_files = {
        p.stem: p
        for p in ply_dir.glob("*.ply")
    }

    common_hashes = sorted(
        set(ifc_files)
        &
        set(ply_files)
    )

    print()
    print("=" * 70)
    print(f"CATEGORY: {category}")
    print("=" * 70)
    print(f"IFC files: {len(ifc_files)}")
    print(f"PLY files: {len(ply_files)}")
    print(f"MATCHED:   {len(common_hashes)}")

    if not common_hashes:
        print("WARNING: No IFC ↔ PLY matches.")
        return 0, 0

    ifc_class = extract_ifc_class(category)

    groups = 0
    views = 0

    for object_hash in common_hashes:

        ifc_path = ifc_files[object_hash]
        ply_path = ply_files[object_hash]

        # IFC
        ifc_asset_id = insert_asset(
            conn,
            dataset_id,
            ifc_path,
            ".ifc",
            "bim",
            ifc_class,
            {
                "category": category,
                "object_hash": object_hash,
                "representation": "IFC",
            },
        )

        # PLY
        ply_asset_id = insert_asset(
            conn,
            dataset_id,
            ply_path,
            ".ply",
            "3d",
            ifc_class,
            {
                "category": category,
                "object_hash": object_hash,
                "representation": "PLY",
            },
        )

        # Group
        group_id = create_group(
            conn,
            dataset_id,
            category,
            object_hash,
            ifc_asset_id,
            ply_asset_id,
        )

        # PNG
        view_count = add_png_views(
            conn,
            dataset_id,
            group_id,
            png_dir,
            object_hash,
        )

        groups += 1
        views += view_count

        # Batch commit
        if groups % COMMIT_EVERY == 0:

            conn.commit()

            print(
                f"Processed {groups}/"
                f"{len(common_hashes)} "
                f"| PNG views: {views}"
            )

    conn.commit()

    print()
    print(f"Completed: {category}")
    print(f"Groups:    {groups}")
    print(f"PNG views: {views}")

    return groups, views


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("NIRMAN BIM MULTIMODAL IMPORTER")
    print("=" * 70)

    conn = get_connection()

    print("PostgreSQL connection: OK")

    dataset_id = get_dataset_id(conn)

    print(f"Dataset ID: {dataset_id}")

    # ========================================================
    # FULL IFCNetCore IMPORT
    # ========================================================

    root = ROOT / "IFCNetCore"

    total_groups = 0
    total_views = 0
    total_categories = 0

    # --------------------------------------------------------
    # Find all IFC categories
    # --------------------------------------------------------

    category_dirs = sorted(
        p
        for p in root.glob("**/Ifc*")
        if p.is_dir()
        and (p / "IFC").exists()
        and (p / "PLY").exists()
        and (p / "PNG").exists()
    )

    print()
    print(
        f"Categories discovered: "
        f"{len(category_dirs)}"
    )

    # --------------------------------------------------------
    # Process categories
    # --------------------------------------------------------

    for category_dir in category_dirs:

        groups, views = process_category(
            conn,
            dataset_id,
            category_dir,
        )

        total_groups += groups
        total_views += views
        total_categories += 1

    # --------------------------------------------------------
    # Close database
    # --------------------------------------------------------

    conn.commit()
    conn.close()

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print()
    print("=" * 70)
    print("NIRMAN BIM IMPORT COMPLETE")
    print("=" * 70)

    print(
        f"Categories processed: {total_categories}"
    )

    print(
        f"Multimodal groups:    {total_groups}"
    )

    print(
        f"PNG views:             {total_views}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()