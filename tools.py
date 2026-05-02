"""
SQL Agent Tools
===============
Three tools the agent can call during the ReAct loop.

Each tool is a plain Python function decorated with @tool.
LangChain reads the function signature + docstring to auto-generate
the JSON Schema that gets sent to Gemma, so good docstrings matter.

Tool dispatch is handled automatically by LangGraph's ToolNode —
you don't need a manual dispatch dict like in the bare Ollama version.
"""

import sqlite3
import json
from langchain_core.tools import tool

DB_PATH = "shop.db"   # set via env var in production


# ─────────────────────────────────────────────
# TOOL 1: Schema introspection
# ─────────────────────────────────────────────

@tool
def get_schema(table_name: str = "") -> str:
    """
    Get database schema information.
    
    Call with no arguments to list all tables.
    Call with a table_name to see its columns, types, and 3 sample rows.
    
    Always call this before writing any SQL — never guess column names.
    
    Args:
        table_name: Name of a specific table, or empty string to list all tables.
    
    Returns:
        JSON string with table info or column details.
    """
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    
    try:
        if not table_name:
            # List all tables in the database
            rows = cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
            result = {"tables": [r[0] for r in rows]}
        else:
            # Get column info for a specific table
            cols = cur.execute(f"PRAGMA table_info({table_name})").fetchall()
            if not cols:
                return json.dumps({"error": f"Table '{table_name}' not found"})
            
            # Fetch sample rows so the model understands the data format
            try:
                samples = cur.execute(
                    f"SELECT * FROM {table_name} LIMIT 3"
                ).fetchall()
                col_names = [c[1] for c in cols]
                sample_dicts = [dict(zip(col_names, row)) for row in samples]
            except Exception:
                sample_dicts = []
            
            result = {
                "table": table_name,
                "columns": [
                    {"name": c[1], "type": c[2], "not_null": bool(c[3]), "pk": bool(c[5])}
                    for c in cols
                ],
                "sample_rows": sample_dicts
            }
        
        return json.dumps(result, indent=2, default=str)
    
    finally:
        conn.close()


# ─────────────────────────────────────────────
# TOOL 2: SQL validation (static check)
# ─────────────────────────────────────────────

@tool
def validate_sql(sql: str) -> str:
    """
    Validate SQL syntax without executing it.
    
    Uses SQLite's EXPLAIN to catch syntax errors before running the query.
    Returns a success confirmation or the specific error message.
    
    Use this when you're unsure about your SQL syntax, especially for
    complex joins, subqueries, or aggregations.
    
    Args:
        sql: The SQL statement to validate.
    
    Returns:
        JSON with valid=True/False and an error message if invalid.
    """
    # Security guard — enforced here, not just in the prompt
    normalized = sql.strip().upper()
    forbidden = ["DROP", "DELETE", "UPDATE", "INSERT", "CREATE", "ALTER", "TRUNCATE"]
    for keyword in forbidden:
        if keyword in normalized.split():
            return json.dumps({
                "valid": False,
                "error": f"Forbidden operation: {keyword}. Only SELECT is permitted."
            })
    
    conn = sqlite3.connect(DB_PATH)
    try:
        # EXPLAIN parses and plans the query without executing it
        conn.execute(f"EXPLAIN {sql}")
        return json.dumps({"valid": True, "message": "SQL syntax is valid"})
    except sqlite3.Error as e:
        return json.dumps({"valid": False, "error": str(e)})
    finally:
        conn.close()


# ─────────────────────────────────────────────
# TOOL 3: Query execution
# ─────────────────────────────────────────────

@tool
def run_query(sql: str) -> str:
    """
    Execute a SELECT SQL query against the database and return results.
    
    If the query fails, the error message is returned so you can
    analyse what went wrong and retry with corrected SQL. This is
    how self-correction works — read the error carefully.
    
    Args:
        sql: A valid SELECT statement to execute.
    
    Returns:
        JSON with column names and rows, or an error object if it fails.
        Results are capped at 50 rows to prevent context overflow.
    """
    # Code-level safety guard (not just a prompt instruction)
    normalized = sql.strip().upper()
    if not normalized.startswith("SELECT") and not normalized.startswith("WITH"):
        return json.dumps({
            "error": "Only SELECT (or WITH...SELECT) queries are permitted.",
            "hint": "Rewrite as a SELECT statement."
        })
    
    conn = sqlite3.connect(DB_PATH)
    try:
        cur = conn.execute(sql)
        columns = [desc[0] for desc in cur.description]
        rows = cur.fetchmany(50)   # cap at 50 rows
        
        # Convert rows to list-of-dicts for readability
        results = [dict(zip(columns, row)) for row in rows]
        
        return json.dumps({
            "columns": columns,
            "rows": results,
            "row_count": len(results),
            "capped": len(rows) == 50
        }, indent=2, default=str)
    
    except sqlite3.Error as e:
        # Return error as data — NOT as an exception.
        # The model READS this error and self-corrects on the next iteration.
        return json.dumps({
            "error": str(e),
            "sql_attempted": sql,
            "hint": "Check column names with get_schema and retry."
        })
    finally:
        conn.close()
