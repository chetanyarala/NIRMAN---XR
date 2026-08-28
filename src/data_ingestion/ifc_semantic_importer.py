from pathlib import Path
import json
import traceback

import ifcopenshell
import psycopg2


# ============================================================
# NIRMAN IFC SEMANTIC VALIDATION IMPORTER
# ============================================================

ROOT = Path(
    "data/raw/bim/BIMObjectDataset/IFCNetCore"
)

DB_CONFIG = {
    "dbname": "nirman",
    "user": "reddyamar",
    "host": "localhost",
    "port": 5432,
}

# IMPORTANT:
# Start with 20 files.
# After validation succeeds, change this to the full dataset.
BATCH_SIZE = 1873


# ============================================================
# DATABASE
# ============================================================

def get_connection():
    return psycopg2.connect(**DB_CONFIG)


# ============================================================
# SAFE VALUE
# ============================================================

def safe_value(value):

    if value is None:
        return None

    try:
        if hasattr(value, "wrappedValue"):
            value = value.wrappedValue
    except Exception:
        pass

    return str(value)


# ============================================================
# FIND DATABASE ASSET
# ============================================================

def get_asset_id(conn, ifc_path):

    with conn.cursor() as cur:

        cur.execute(
            """
            SELECT asset_id
            FROM data_assets
            WHERE file_path = %s
            LIMIT 1
            """,
            (str(ifc_path),)
        )

        row = cur.fetchone()

        if row:
            return row[0]

    return None


# ============================================================
# FIND BIM PRODUCT
# ============================================================

def find_bim_product(model):

    spatial_classes = {
        "IfcSite",
        "IfcBuilding",
        "IfcBuildingStorey",
        "IfcSpace",
    }

    products = []

    try:
        all_products = model.by_type("IfcProduct")
    except Exception:
        return None

    for product in all_products:

        try:
            if product.is_a() in spatial_classes:
                continue

            products.append(product)

        except Exception:
            continue

    if not products:
        return None

    return products[0]


# ============================================================
# SPATIAL CONTAINER
# ============================================================

def get_spatial_container(model, product):

    try:

        for relation in model.by_type(
            "IfcRelContainedInSpatialStructure"
        ):

            try:

                if product in relation.RelatedElements:

                    container = relation.RelatingStructure

                    return {
                        "type": container.is_a(),
                        "name": getattr(
                            container,
                            "Name",
                            None
                        ),
                        "global_id": getattr(
                            container,
                            "GlobalId",
                            None
                        ),
                    }

            except Exception:
                continue

    except Exception:
        pass

    return None


# ============================================================
# STOREY / BUILDING
# ============================================================

def get_storey_and_building(model, product):

    storey_name = None
    building_name = None

    spatial = get_spatial_container(
        model,
        product
    )

    if not spatial:
        return storey_name, building_name

    if spatial["type"] == "IfcBuildingStorey":

        storey_name = spatial["name"]

        try:

            for relation in model.by_type(
                "IfcRelAggregates"
            ):

                if relation.RelatingObject.is_a(
                    "IfcBuilding"
                ):

                    for obj in relation.RelatedObjects:

                        if obj == relation.RelatingObject:
                            continue

        except Exception:
            pass

    return storey_name, building_name


# ============================================================
# CREATE SEMANTIC RECORD
# ============================================================

def create_semantic_record(
    conn,
    asset_id,
    model,
    product,
    ifc_path
):

    spatial = get_spatial_container(
        model,
        product
    )

    storey_name, building_name = (
        get_storey_and_building(
            model,
            product
        )
    )

    spatial_type = None
    spatial_global_id = None

    if spatial:

        spatial_type = spatial["type"]
        spatial_global_id = spatial["global_id"]

    metadata = {
        "source_file": str(ifc_path),
        "schema": model.schema,
    }

    with conn.cursor() as cur:

        cur.execute(
            """
            INSERT INTO bim_semantics
            (
                asset_id,
                global_id,
                ifc_class,
                name,
                object_type,
                schema,
                building_name,
                storey_name,
                spatial_container_type,
                spatial_container_global_id,
                metadata
            )
            VALUES
            (
                %s,%s,%s,%s,%s,
                %s,%s,%s,%s,%s,%s
            )

            ON CONFLICT(asset_id)
            DO UPDATE SET

                global_id =
                    EXCLUDED.global_id,

                ifc_class =
                    EXCLUDED.ifc_class,

                name =
                    EXCLUDED.name,

                object_type =
                    EXCLUDED.object_type,

                schema =
                    EXCLUDED.schema,

                building_name =
                    EXCLUDED.building_name,

                storey_name =
                    EXCLUDED.storey_name,

                spatial_container_type =
                    EXCLUDED.spatial_container_type,

                spatial_container_global_id =
                    EXCLUDED.spatial_container_global_id,

                metadata =
                    EXCLUDED.metadata

            RETURNING semantic_id
            """,
            (
                asset_id,
                getattr(
                    product,
                    "GlobalId",
                    None
                ),
                product.is_a(),
                getattr(
                    product,
                    "Name",
                    None
                ),
                getattr(
                    product,
                    "ObjectType",
                    None
                ),
                model.schema,
                building_name,
                storey_name,
                spatial_type,
                spatial_global_id,
                json.dumps(metadata),
            )
        )

        return cur.fetchone()[0]


# ============================================================
# PROPERTY EXTRACTION
# ============================================================

def extract_properties(
    conn,
    semantic_id,
    product
):

    count = 0

    try:
        definitions = getattr(
            product,
            "IsDefinedBy",
            []
        )

        for relation in definitions:

            try:

                if not relation.is_a(
                    "IfcRelDefinesByProperties"
                ):
                    continue

                prop_def = (
                    relation.RelatingPropertyDefinition
                )

                if not prop_def:
                    continue

                if not prop_def.is_a(
                    "IfcPropertySet"
                ):
                    continue

                property_set = getattr(
                    prop_def,
                    "Name",
                    None
                )

                for prop in prop_def.HasProperties:

                    try:

                        property_name = getattr(
                            prop,
                            "Name",
                            None
                        )

                        nominal_value = getattr(
                            prop,
                            "NominalValue",
                            None
                        )

                        property_value = safe_value(
                            nominal_value
                        )

                        value_type = None

                        if nominal_value is not None:

                            try:
                                value_type = (
                                    nominal_value.is_a()
                                )
                            except Exception:
                                value_type = type(
                                    nominal_value
                                ).__name__

                        with conn.cursor() as cur:

                            cur.execute(
                                """
                                INSERT INTO bim_properties
                                (
                                    semantic_id,
                                    property_set,
                                    property_name,
                                    property_value,
                                    value_type
                                )
                                VALUES
                                (%s,%s,%s,%s,%s)

                                ON CONFLICT
                                (
                                    semantic_id,
                                    property_set,
                                    property_name
                                )
                                DO UPDATE SET
                                    property_value =
                                        EXCLUDED.property_value,
                                    value_type =
                                        EXCLUDED.value_type
                                """,
                                (
                                    semantic_id,
                                    property_set,
                                    property_name,
                                    property_value,
                                    value_type,
                                )
                            )

                        count += 1

                    except Exception:
                        continue

            except Exception:
                continue

    except Exception:
        pass

    return count


# ============================================================
# QUANTITY EXTRACTION
# ============================================================

def extract_quantities(
    conn,
    semantic_id,
    product
):

    count = 0

    try:

        definitions = getattr(
            product,
            "IsDefinedBy",
            []
        )

        for relation in definitions:

            try:

                if not relation.is_a(
                    "IfcRelDefinesByProperties"
                ):
                    continue

                prop_def = (
                    relation.RelatingPropertyDefinition
                )

                if not prop_def:
                    continue

                if not prop_def.is_a(
                    "IfcElementQuantity"
                ):
                    continue

                quantity_set = getattr(
                    prop_def,
                    "Name",
                    None
                )

                for quantity in prop_def.Quantities:

                    try:

                        quantity_name = getattr(
                            quantity,
                            "Name",
                            None
                        )

                        value = None
                        quantity_type = None

                        if quantity.is_a(
                            "IfcQuantityLength"
                        ):

                            value = quantity.LengthValue
                            quantity_type = "Length"

                        elif quantity.is_a(
                            "IfcQuantityArea"
                        ):

                            value = quantity.AreaValue
                            quantity_type = "Area"

                        elif quantity.is_a(
                            "IfcQuantityVolume"
                        ):

                            value = quantity.VolumeValue
                            quantity_type = "Volume"

                        elif quantity.is_a(
                            "IfcQuantityCount"
                        ):

                            value = quantity.CountValue
                            quantity_type = "Count"

                        elif quantity.is_a(
                            "IfcQuantityWeight"
                        ):

                            value = quantity.WeightValue
                            quantity_type = "Weight"

                        if value is None:
                            continue

                        with conn.cursor() as cur:

                            cur.execute(
                                """
                                INSERT INTO bim_quantities
                                (
                                    semantic_id,
                                    quantity_set,
                                    quantity_name,
                                    value,
                                    unit,
                                    quantity_type
                                )
                                VALUES
                                (%s,%s,%s,%s,%s,%s)

                                ON CONFLICT
                                (
                                    semantic_id,
                                    quantity_set,
                                    quantity_name
                                )
                                DO UPDATE SET
                                    value =
                                        EXCLUDED.value,
                                    unit =
                                        EXCLUDED.unit,
                                    quantity_type =
                                        EXCLUDED.quantity_type
                                """,
                                (
                                    semantic_id,
                                    quantity_set,
                                    quantity_name,
                                    value,
                                    None,
                                    quantity_type,
                                )
                            )

                        count += 1

                    except Exception:
                        continue

            except Exception:
                continue

    except Exception:
        pass

    return count


# ============================================================
# MATERIAL EXTRACTION
# ============================================================

def extract_materials(
    conn,
    semantic_id,
    model,
    product
):

    count = 0

    try:

        for relation in model.by_type(
            "IfcRelAssociatesMaterial"
        ):

            try:

                if product not in relation.RelatedObjects:
                    continue

                material = relation.RelatingMaterial

                if not material:
                    continue

                if material.is_a(
                    "IfcMaterial"
                ):

                    material_name = getattr(
                        material,
                        "Name",
                        None
                    )

                    if material_name:

                        with conn.cursor() as cur:

                            cur.execute(
                                """
                                INSERT INTO bim_materials
                                (
                                    semantic_id,
                                    material_name,
                                    material_type
                                )
                                VALUES
                                (%s,%s,%s)

                                ON CONFLICT
                                (
                                    semantic_id,
                                    material_name
                                )
                                DO UPDATE SET
                                    material_type =
                                        EXCLUDED.material_type
                                """,
                                (
                                    semantic_id,
                                    material_name,
                                    "IfcMaterial",
                                )
                            )

                        count += 1

                elif material.is_a(
                    "IfcMaterialLayerSetUsage"
                ):

                    layer_set = material.ForLayerSet

                    for layer in layer_set.MaterialLayers:

                        if not layer.Material:
                            continue

                        material_name = getattr(
                            layer.Material,
                            "Name",
                            None
                        )

                        if not material_name:
                            continue

                        with conn.cursor() as cur:

                            cur.execute(
                                """
                                INSERT INTO bim_materials
                                (
                                    semantic_id,
                                    material_name,
                                    material_type
                                )
                                VALUES
                                (%s,%s,%s)

                                ON CONFLICT
                                (
                                    semantic_id,
                                    material_name
                                )
                                DO UPDATE SET
                                    material_type =
                                        EXCLUDED.material_type
                                """,
                                (
                                    semantic_id,
                                    material_name,
                                    "IfcMaterialLayerSetUsage",
                                )
                            )

                        count += 1

            except Exception:
                continue

    except Exception:
        pass

    return count


# ============================================================
# PROCESS ONE FILE
# ============================================================

def process_ifc(conn, ifc_path):

    asset_id = get_asset_id(
        conn,
        ifc_path
    )

    if asset_id is None:

        return {
            "success": False,
            "reason": "asset_not_registered",
            "semantic": 0,
            "properties": 0,
            "quantities": 0,
            "materials": 0,
        }

    model = ifcopenshell.open(
        str(ifc_path)
    )

    product = find_bim_product(
        model
    )

    if product is None:

        return {
            "success": False,
            "reason": "no_bim_product",
            "semantic": 0,
            "properties": 0,
            "quantities": 0,
            "materials": 0,
        }

    semantic_id = create_semantic_record(
        conn,
        asset_id,
        model,
        product,
        ifc_path
    )

    property_count = extract_properties(
        conn,
        semantic_id,
        product
    )

    quantity_count = extract_quantities(
        conn,
        semantic_id,
        product
    )

    material_count = extract_materials(
        conn,
        semantic_id,
        model,
        product
    )

    conn.commit()

    return {
        "success": True,
        "reason": None,
        "semantic": 1,
        "properties": property_count,
        "quantities": quantity_count,
        "materials": material_count,
        "ifc_class": product.is_a(),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("NIRMAN IFC SEMANTIC VALIDATION")
    print("=" * 70)

    conn = get_connection()

    print(
        "PostgreSQL connection: OK"
    )

    # --------------------------------------------------------
    # DISCOVER IFC FILES
    # --------------------------------------------------------

    ifc_files = sorted(
        ROOT.rglob("*.ifc")
    )

    print()
    print(
        "IFC files discovered:",
        len(ifc_files)
    )

    selected_files = ifc_files[
        :BATCH_SIZE
    ]

    print(
        "Files selected:",
        len(selected_files)
    )

    # --------------------------------------------------------
    # COUNTERS
    # --------------------------------------------------------

    successful = 0
    failed = 0

    semantic_total = 0
    property_total = 0
    quantity_total = 0
    material_total = 0

    failures = []

    # --------------------------------------------------------
    # PROCESS
    # --------------------------------------------------------

    for index, ifc_path in enumerate(
        selected_files,
        start=1
    ):

        print()
        print(
            f"[{index}/{len(selected_files)}]",
            ifc_path
        )

        try:

            result = process_ifc(
                conn,
                ifc_path
            )

            if result["success"]:

                successful += 1

                semantic_total += (
                    result["semantic"]
                )

                property_total += (
                    result["properties"]
                )

                quantity_total += (
                    result["quantities"]
                )

                material_total += (
                    result["materials"]
                )

                print(
                    "  ✓",
                    result["ifc_class"],
                    "| properties:",
                    result["properties"],
                    "| quantities:",
                    result["quantities"],
                    "| materials:",
                    result["materials"]
                )

            else:

                failed += 1

                failures.append(
                    (
                        str(ifc_path),
                        result["reason"]
                    )
                )

                print(
                    "  ✗",
                    result["reason"]
                )

        except Exception as exc:

            failed += 1

            failures.append(
                (
                    str(ifc_path),
                    str(exc)
                )
            )

            print(
                "  ✗ ERROR:",
                exc
            )

            traceback.print_exc()

            try:
                conn.rollback()
            except Exception:
                pass

    conn.close()

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("VALIDATION COMPLETE")
    print("=" * 70)

    print(
        f"Files attempted:       {len(selected_files)}"
    )

    print(
        f"Successful:            {successful}"
    )

    print(
        f"Failed:                {failed}"
    )

    print()

    print(
        f"Semantic records:      {semantic_total}"
    )

    print(
        f"Properties extracted:  {property_total}"
    )

    print(
        f"Quantities extracted:  {quantity_total}"
    )

    print(
        f"Materials extracted:   {material_total}"
    )

    # --------------------------------------------------------
    # FAILURES
    # --------------------------------------------------------

    if failures:

        print()
        print(
            "FAILED FILES:"
        )

        for path, reason in failures:

            print(
                " -",
                path
            )

            print(
                "   Reason:",
                reason
            )

    print("=" * 70)


if __name__ == "__main__":
    main()  