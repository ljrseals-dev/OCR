"""Post-processing utilities: tables, reading order, block merge."""

from .tables import blocks_to_table_html, table_to_markdown
from .reading_order import merge_adjacent_blocks

__all__ = [
    "blocks_to_table_html",
    "table_to_markdown",
    "merge_adjacent_blocks",
]
