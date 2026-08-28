from pathlib import Path
from collections import Counter
import re

ROOTS = [
    Path("data/raw/bim/IFC_extracted_elements_dataset_part_2"),
    Path("data/raw/bim/IFC_extracted_elements_dataset_part_3"),
]

pattern = re.compile(r"_?(Ifc[A-Za-z0-9]+)$")

classes = Counter()
total = 0
extensionless = 0
obj_files = 0


for root in ROOTS:

    print(f"\nScanning: {root}")

    for path in root.iterdir():

        if not path.is_file():
            continue

        total += 1

        if path.suffix.lower() == ".obj":
            obj_files += 1
            stem = path.stem
        else:
            extensionless += 1
            stem = path.name

        match = pattern.search(stem)

        if match:
            classes[match.group(1)] += 1


print("\n" + "=" * 70)
print("NIRMAN IFC CLASS AUDIT")
print("=" * 70)

print(f"Total files:       {total:,}")
print(f"OBJ files:         {obj_files:,}")
print(f"Extensionless:     {extensionless:,}")

print("\nIFC classes:")

for cls, count in classes.most_common():
    print(f"{cls:40} {count:,}")

print("\nUnique IFC classes:", len(classes))