import json
import re
import sqlite3
from pathlib import Path

from fastmcp import FastMCP


DATABASE_PATH = Path(__file__).resolve().with_name("database.db")
DATABASE_URI = f"{DATABASE_PATH.as_uri()}?mode=ro"
DATABASE_RW_URI = f"{DATABASE_PATH.as_uri()}?mode=rw"
mcp = FastMCP("SQL-Database-Server")


def _connect_read_only() -> sqlite3.Connection:
    return sqlite3.connect(DATABASE_URI, uri=True)


def _connect_read_write() -> sqlite3.Connection:
    return sqlite3.connect(DATABASE_RW_URI, uri=True)


def _quote_identifier(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


@mcp.tool
def get_schema() -> str:
    """Return the records table definition and up to three sample rows."""
    try:
        with _connect_read_only() as connection:
            schema_row = connection.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'records'"
            ).fetchone()
            if schema_row is None:
                return "SQL error: table 'records' does not exist. Run python load_data.py first."
            rows = connection.execute("SELECT * FROM records LIMIT 3").fetchall()
            columns = [
                description[0]
                for description in connection.execute("SELECT * FROM records LIMIT 0").description
            ]
        return json.dumps(
            {"schema": schema_row[0], "sample_rows": [dict(zip(columns, row)) for row in rows]},
            default=str,
        )
    except sqlite3.Error as exc:
        return f"SQL error: {exc}"


@mcp.tool
def run_sql_query(sql: str) -> str:
    """Execute a read-only SELECT or WITH query and return its columns and rows."""
    if not re.match(r"^\s*(SELECT|WITH)\b", sql, flags=re.IGNORECASE):
        return "Query rejected: only SELECT or WITH queries are allowed."

    try:
        with _connect_read_only() as connection:
            cursor = connection.execute(sql)
            columns = [description[0] for description in cursor.description or ()]
            rows = cursor.fetchall()
        return json.dumps(
            {"columns": columns, "rows": [list(row) for row in rows]},
            default=str,
        )
    except sqlite3.Error as exc:
        return f"SQL error: {exc}"


def _has_top_level_where(sql: str) -> bool:
    index = 0
    depth = 0
    while index < len(sql):
        char = sql[index]
        if char in {"'", '"', "`"}:
            quote = char
            index += 1
            while index < len(sql):
                if sql[index] == quote:
                    if index + 1 < len(sql) and sql[index + 1] == quote:
                        index += 2
                        continue
                    index += 1
                    break
                index += 1
            continue
        if char == "[":
            closing = sql.find("]", index + 1)
            index = len(sql) if closing == -1 else closing + 1
            continue
        if sql.startswith("--", index):
            newline = sql.find("\n", index + 2)
            index = len(sql) if newline == -1 else newline + 1
            continue
        if sql.startswith("/*", index):
            closing = sql.find("*/", index + 2)
            index = len(sql) if closing == -1 else closing + 2
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and sql[index : index + 5].upper() == "WHERE":
            previous = sql[index - 1] if index else ""
            following = sql[index + 5] if index + 5 < len(sql) else ""
            if not (previous.isalnum() or previous in "_$") and not (
                following.isalnum() or following in "_$"
            ):
                return True
        index += 1
    return False


@mcp.tool
def execute_write_query(sql: str) -> str:
    """Execute one INSERT, UPDATE, or DELETE query and report affected rows."""
    match = re.match(r"^\s*(INSERT|UPDATE|DELETE)\b", sql, flags=re.IGNORECASE)
    if match is None:
        return "Query rejected: only INSERT, UPDATE, or DELETE queries are allowed."

    statement_type = match.group(1).upper()
    if statement_type in {"UPDATE", "DELETE"} and not _has_top_level_where(sql):
        return (
            f"Query rejected: {statement_type} queries must include a WHERE clause "
            "to prevent modifying every row."
        )

    connection: sqlite3.Connection | None = None
    try:
        connection = _connect_read_write()
        connection.execute("BEGIN")
        cursor = connection.execute(sql)
        if cursor.description is not None:
            cursor.fetchall()
        rows_affected = cursor.rowcount
        connection.commit()
        return json.dumps({"rows_affected": rows_affected})
    except sqlite3.Error as exc:
        if connection is not None:
            connection.rollback()
        return f"SQL error: {exc}"
    finally:
        if connection is not None:
            connection.close()


@mcp.tool
def add_column(table_name: str, column_name: str, column_type: str = "TEXT") -> str:
    """Add a column using a safe SQLite type; table and column names must be simple identifiers."""
    identifier_pattern = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
    if not identifier_pattern.fullmatch(table_name):
        return "Query rejected: table_name must be a simple SQL identifier."
    if not identifier_pattern.fullmatch(column_name):
        return "Query rejected: column_name must be a simple SQL identifier."

    normalized_type = column_type.strip().upper()
    if normalized_type not in {"TEXT", "INTEGER", "REAL", "BLOB"}:
        return "Query rejected: column_type must be TEXT, INTEGER, REAL, or BLOB."

    connection: sqlite3.Connection | None = None
    try:
        connection = _connect_read_write()
        connection.execute("BEGIN")
        table = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table_name,),
        ).fetchone()
        if table is None:
            raise sqlite3.OperationalError(f"table '{table_name}' does not exist.")

        columns = {
            row[1].casefold()
            for row in connection.execute(
                f"PRAGMA table_info({_quote_identifier(table_name)})"
            ).fetchall()
        }
        if column_name.casefold() in columns:
            raise sqlite3.OperationalError(
                f"column '{column_name}' already exists in table '{table_name}'."
            )

        sql = (
            f"ALTER TABLE {_quote_identifier(table_name)} "
            f"ADD COLUMN {_quote_identifier(column_name)} {normalized_type}"
        )
        connection.execute(sql)
        connection.commit()
        return json.dumps(
            {
                "column_added": column_name,
                "table": table_name,
                "type": normalized_type,
                "sql_executed": sql,
            }
        )
    except sqlite3.Error as exc:
        if connection is not None:
            connection.rollback()
        return f"SQL error: {exc}"
    finally:
        if connection is not None:
            connection.close()


@mcp.tool
def drop_column(table_name: str, column_name: str) -> str:
    """Remove one named column from an existing table without allowing arbitrary DDL."""
    identifier_pattern = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
    if not identifier_pattern.fullmatch(table_name):
        return "Query rejected: table_name must be a simple SQL identifier."
    if not identifier_pattern.fullmatch(column_name):
        return "Query rejected: column_name must be a simple SQL identifier."

    connection: sqlite3.Connection | None = None
    try:
        connection = _connect_read_write()
        connection.execute("BEGIN")
        table = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table_name,),
        ).fetchone()
        if table is None:
            raise sqlite3.OperationalError(f"table '{table_name}' does not exist.")

        columns = {
            row[1].casefold()
            for row in connection.execute(
                f"PRAGMA table_info({_quote_identifier(table_name)})"
            ).fetchall()
        }
        if column_name.casefold() not in columns:
            raise sqlite3.OperationalError(
                f"column '{column_name}' does not exist in table '{table_name}'."
            )

        sql = (
            f"ALTER TABLE {_quote_identifier(table_name)} "
            f"DROP COLUMN {_quote_identifier(column_name)}"
        )
        connection.execute(sql)
        connection.commit()
        return json.dumps(
            {
                "column_dropped": column_name,
                "table": table_name,
                "sql_executed": sql,
            }
        )
    except sqlite3.Error as exc:
        if connection is not None:
            connection.rollback()
        return f"SQL error: {exc}"
    finally:
        if connection is not None:
            connection.close()


@mcp.tool
def tag_records_by_study_hours() -> str:
    """Add or refresh tag_as_hours: good above five study hours, poor otherwise."""
    connection: sqlite3.Connection | None = None
    try:
        connection = _connect_read_write()
        connection.execute("BEGIN")
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(records)").fetchall()
        }
        if not columns:
            raise sqlite3.OperationalError(
                "table 'records' does not exist. Run python load_data.py first."
            )
        if "study_hours_per_day" not in columns:
            raise sqlite3.OperationalError(
                "column 'study_hours_per_day' does not exist in table 'records'."
            )

        sql_executed = []
        column_added = "tag_as_hours" not in columns
        if column_added:
            add_column_sql = "ALTER TABLE records ADD COLUMN tag_as_hours TEXT"
            connection.execute(add_column_sql)
            sql_executed.append(add_column_sql)

        update_sql = (
            "UPDATE records SET tag_as_hours = "
            "CASE WHEN study_hours_per_day > 5 THEN 'good' ELSE 'poor' END"
        )
        cursor = connection.execute(update_sql)
        sql_executed.append(update_sql)
        rows_affected = cursor.rowcount
        good_rows, poor_rows = connection.execute(
            "SELECT "
            "SUM(CASE WHEN tag_as_hours = 'good' THEN 1 ELSE 0 END), "
            "SUM(CASE WHEN tag_as_hours = 'poor' THEN 1 ELSE 0 END) "
            "FROM records"
        ).fetchone()
        connection.commit()
        return json.dumps(
            {
                "column_added": column_added,
                "rows_affected": rows_affected,
                "good_rows": good_rows or 0,
                "poor_rows": poor_rows or 0,
                "sql_executed": sql_executed,
            }
        )
    except sqlite3.Error as exc:
        if connection is not None:
            connection.rollback()
        return f"SQL error: {exc}"
    finally:
        if connection is not None:
            connection.close()


@mcp.tool
def drop_tag_as_hours_column() -> str:
    """Remove only the tag_as_hours column from the records table."""
    connection: sqlite3.Connection | None = None
    try:
        connection = _connect_read_write()
        connection.execute("BEGIN")
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(records)").fetchall()
        }
        if not columns:
            raise sqlite3.OperationalError(
                "table 'records' does not exist. Run python load_data.py first."
            )
        if "tag_as_hours" not in columns:
            raise sqlite3.OperationalError(
                "column 'tag_as_hours' does not exist in table 'records'."
            )

        sql = "ALTER TABLE records DROP COLUMN tag_as_hours"
        connection.execute(sql)
        connection.commit()
        return json.dumps({"column_dropped": "tag_as_hours", "sql_executed": sql})
    except sqlite3.Error as exc:
        if connection is not None:
            connection.rollback()
        return f"SQL error: {exc}"
    finally:
        if connection is not None:
            connection.close()


if __name__ == "__main__":
    mcp.run()
