from .connection import get_database, get_collection, close_connection, check_connection
from .queries import (
    search_solutions,
    get_solution_by_id,
    update_manual_classification,
    update_automatic_classification,
    get_all_data_sources,
    get_classification_statistics
)

__all__ = [
    "get_database",
    "get_collection",
    "close_connection",
    "check_connection",
    "search_solutions",
    "get_solution_by_id",
    "update_manual_classification",
    "update_automatic_classification",
    "get_all_data_sources",
    "get_classification_statistics"
]