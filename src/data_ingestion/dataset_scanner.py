from pathlib import Path
from collections import Counter

ROOT = Path("data/raw")


def format_size(size):
    if size < 1024:
        return f"{size} B"
    elif size < 1024**2:
        return f"{size / 1024:.2f} KB"
    elif size < 1024**3:
        return f"{size / (1024**2):.2f} MB"
    else:
        return f"{size / (1024**3):.2f} GB"


def scan_folder(folder):
    files = [p for p in folder.rglob("*") if p.is_file()]

    extensions = Counter(
        p.suffix.lower() if p.suffix else "[no extension]"
        for p in files
    )

    total_size = sum(p.stat().st_size for p in files)

    return files, extensions, total_size


def main():

    print("=" * 70)
    print("NIRMAN DATASET AUDIT")
    print("=" * 70)
    print(f"Root directory: {ROOT.resolve()}")
    print()

    if not ROOT.exists():
        print("ERROR: data/raw does not exist.")
        return

    # Treat the first-level folders as datasets/categories
    top_level = [p for p in ROOT.iterdir() if p.is_dir()]

    if not top_level:
        print("No folders found inside data/raw.")
        return

    for category in sorted(top_level):

        print("=" * 70)
        print(f"CATEGORY: {category.name}")
        print("=" * 70)

        datasets = [
            p for p in category.iterdir()
            if p.is_dir()
        ]

        if not datasets:
            print("No dataset folders found.")
            print()
            continue

        for dataset in sorted(datasets):

            files, extensions, total_size = scan_folder(dataset)

            print()
            print(f"DATASET: {dataset.name}")
            print(f"Path: {dataset}")
            print(f"Files: {len(files)}")
            print(f"Total size: {format_size(total_size)}")

            print("File types:")

            for ext, count in extensions.most_common():
                print(f"  {ext:15} {count}")

            # Show a few representative files
            print("Example files:")

            for file in files[:5]:
                print(f"  {file}")

            print()

    print("=" * 70)
    print("AUDIT COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()