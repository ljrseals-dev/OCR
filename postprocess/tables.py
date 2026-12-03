"""Table reconstruction and serialization helpers."""
import html
from typing import Any


def blocks_to_table_html(blocks: list[Any]) -> str:
    """Convert table blocks to HTML if the engine provided structured cells."""
    tables = [b for b in blocks if getattr(b, "label", "") == "Table"]
    if not tables:
        return ""
    parts = ["<table>"]
    for t in tables:
        rows = getattr(t, "rows", None)
        if rows:
            for row in rows:
                parts.append("<tr>")
                for cell in row:
                    parts.append(f"<td>{html.escape(str(cell))}</td>")
                parts.append("</tr>")
        else:
            parts.append(f"<caption>{html.escape(getattr(t, 'text', ''))}</caption>")
    parts.append("</table>")
    return "\n".join(parts)


def table_to_markdown(grid: list[list[str]]) -> str:
    """Convert a list-of-lists grid to a Markdown table."""
    if not grid:
        return ""
    header = "| " + " | ".join(str(c) for c in grid[0]) + " |"
    sep = "| " + " | ".join("---" for _ in grid[0]) + " |"
    body = "\n".join("| " + " | ".join(str(c) for c in row) + " |" for row in grid[1:])
    return "\n".join([header, sep, body])
