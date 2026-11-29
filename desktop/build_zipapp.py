"""Package the Tk workbench and shared solver as a reproducible Python zipapp."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def build(root: Path) -> bytes:
    inputs = {
        "__main__.py": root / "desktop" / "pyfei_desktop.py",
        "pyfea_solver.py": root / "streamlit" / "pyfea_solver.py",
        "LICENSE": root / "LICENSE",
        "NOTICE": root / "NOTICE",
    }
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for name, path in sorted(inputs.items()):
            # Git checkouts can apply platform-specific newlines.
            raw = path.read_text(encoding="utf-8").encode("utf-8")
            if name.endswith(".py"):
                compile(raw, name, "exec")
            entry = ZipInfo(name, date_time=(2000, 1, 1, 0, 0, 0))
            archive.writestr(entry, raw, compress_type=ZIP_DEFLATED, compresslevel=9)
    return buffer.getvalue()


def main():
    root = Path(__file__).resolve().parents[1]
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=root / "desktop" / "PyFEI_Desktop.pyz")
    args = parser.parse_args()
    content = build(root)
    if args.output.exists():
        if args.output.read_bytes() != content:
            parser.error("The output already exists with different content. Choose a new destination.")
    else:
        with args.output.open("xb") as output:
            output.write(content)
    print(f"{args.output.name} · SHA-256 {sha256(content).hexdigest()}")


if __name__ == "__main__":
    main()
