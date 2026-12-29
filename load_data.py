import argparse
import sqlite3
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
DATABASE_PATH = PROJECT_DIR / "database.db"
SUPPORTED_SUFFIXES = {".csv", ".xlsx"}


def find_input_file(requested_path: str | None) -> Path:
    if requested_path:
        path = Path(requested_path)
        if not path.is_absolute():
            path = PROJECT_DIR / path
        if not path.is_file():
            raise FileNotFoundError(f"Input file not found: {path}")
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError("Input file must have a .csv or .xlsx extension.")
        return path

    input_files = sorted(
        path
        for path in PROJECT_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )
    if not input_files:
        raise FileNotFoundError(
            f"No .csv or .xlsx file found in {PROJECT_DIR}. "
            "Add your data file and run this script again."
        )
    if len(input_files) > 1:
        names = ", ".join(path.name for path in input_files)
        raise ValueError(
            f"Found multiple data files ({names}). "
            "Choose one with: python load_data.py <filename>"
        )
    return input_files[0]


def load_frame(input_path: Path) -> pd.DataFrame:
    if input_path.suffix.lower() == ".csv":
        frame = pd.read_csv(input_path)
    else:
        frame = pd.read_excel(input_path, engine="openpyxl")

    frame.columns = [str(column).strip().lower().replace(" ", "_") for column in frame.columns]
    if any(not column for column in frame.columns):
        raise ValueError("Column names must not be empty.")
    if not frame.columns.is_unique:
        raise ValueError(
            "Column names are not unique after cleaning. Rename the conflicting columns "
            "in your source file and try again."
        )
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Load a CSV or XLSX file into database.db.")
    parser.add_argument(
        "file",
        nargs="?",
        help="Optional .csv or .xlsx filename (defaults to the only supported file in this folder).",
    )
    args = parser.parse_args()

    try:
        input_path = find_input_file(args.file)
        frame = load_frame(input_path)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    with sqlite3.connect(DATABASE_PATH) as connection:
        frame.to_sql("records", connection, if_exists="replace", index=False)
        schema = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'records'"
        ).fetchone()
        sample_rows = pd.read_sql_query("SELECT * FROM records LIMIT 3", connection)

    print(f"Loaded {len(frame)} rows from {input_path.name} into {DATABASE_PATH.name}.")
    print("\nTable schema:")
    print(schema[0] if schema else "No table schema found.")
    print("\nFirst 3 rows:")
    print(sample_rows.to_string(index=False))


if __name__ == "__main__":
    main()
