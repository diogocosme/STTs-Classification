from typing import Optional, List, Dict, Any, Tuple
from bson import ObjectId
from datetime import datetime
from .connection import get_collection

def _get_data_source_id(data_source: str) -> Optional[ObjectId]:
    """
    Retrieves the ObjectId for a given data source name.
    
    Args:
        data_source: Name of the data source
    """
    
    collection = get_collection("Source_Catalogs")
    
    if collection is not None:
        try:
            doc = collection.find_one({"short_name": data_source}, {"_id": 1})
            if doc:
                return ObjectId(str(doc["_id"]))
        except Exception as e:
            print(f"Error retrieving data source ID: {e}")
            
    return None

def search_solutions(
    name: str,
    data_source: str,
    page_number: Optional[int] = None,
    limit: int = 5
) -> List[Dict[str, Any]]:
    """
    Search for solutions in MongoDB with optional filters.
    
    Args:
        name: Solution name to search for (case-insensitive partial match)
        data_source: Exact match for data source
        page_number: Exact match for page number
        limit: Maximum number of results to return
        
    Returns:
        List of matching solution documents
    """
    collection = get_collection()
    if collection is None:
        return []
    
    queries = []
    # Case-insensitive partial match
    queries.append({"name": {"$regex": name, "$options": "i"}})
    data_source_id = _get_data_source_id(data_source)
    queries.append({"source_catalog_id": data_source_id})
    
    if page_number is not None:
        queries.append({"metadata.page": str(page_number)})
    
    query = {"$and": queries}
        
    # print(f"Search query: {query}")
    
    try:
        return collection.find(query).to_list(length=limit)
    except Exception as e:
        print(f"Error searching solutions: {e}")
        return []
    

def get_solution_by_id(solution_id: str) -> Optional[Dict[str, Any]]:
    """
    Retrieves a single solution by its MongoDB ObjectId.
    
    Args:
        solution_id: The string representation of the ObjectId
        
    Returns:
        Solution document or None if not found
    """
    collection = get_collection()
    if collection is None:
        return None
    
    try:
        object_id = ObjectId(solution_id)
        return collection.find_one({"_id": object_id})
    except Exception as e:
        print(f"Error retrieving solution: {e}")
        return None
    

def update_automatic_classification(
    solution_id: str,
    classification_data: Dict[str, Any]
) -> Tuple[bool, Optional[str]]:

    collection = get_collection()
    if collection is None:
        return False, "Collection not found"
    
    try:
        object_id = ObjectId(solution_id)
        
        push_updates = {}
        set_updates = {}
        
        if "step_1_classification" in classification_data:
            field_name = "step_1_classification.automatic"
            push_updates[field_name] = classification_data["step_1_classification"]
            set_updates["step_1_classification.valid_index"] = -1
            
        elif "step_2_classification" in classification_data:
            #!TODO: Implement Step 2 classification update
            print("Step 2 classification update not yet implemented.")
            
        elif "taxonomy" in classification_data:
            field_name = "taxonomy.automatic"
            push_updates[field_name] = classification_data["taxonomy"]
            set_updates["taxonomy.valid_index"] = -1
        
        else:
            raise ValueError("No valid classification data provided.")
            
        
        result = collection.update_one({"_id": object_id}, {"$set": set_updates, "$push": push_updates})
        return result.modified_count > 0, "Success"
    except Exception as e:
        print(f"Error updating classification: {e}")
        return False, str(e)


def update_manual_classification(
    solution_id: str,
    classification_data: Dict[str, Any]
) -> Tuple[bool, Optional[str]]:
    """
    Updates the classification for a solution.
    
    Args:
        solution_id: The string representation of the ObjectId
        classification_data: The classification data to save
        
    Returns:
        True if update was successful, False otherwise
    """
    collection = get_collection()
    if collection is None:
        return False, "Collection not found"
    
    try:
        object_id = ObjectId(solution_id)
        
        updates = {}
        
        metadata = {
            "timestamp": datetime.now(datetime.timezone.utc)
        }
        
        if "step_1_classification" in classification_data:
            field_name = "step_1_classification.manual"
            updates[field_name] = classification_data["step_1_classification"]
            updates[field_name].update(metadata)
            
        elif "step_2_classification" in classification_data:
            #!TODO: Implement Step 2 classification update
            print("Step 2 classification update not yet implemented.")
            
        elif "taxonomy" in classification_data:
            field_name = "taxonomy.manual"
            updates[field_name] = classification_data["taxonomy"]
            updates[field_name].update(metadata)
        
        else:
            raise ValueError("No valid classification data provided.")
            
        
        result = collection.update_one({"_id": object_id}, {"$set": updates})
        return result.modified_count > 0, "Success"
    except Exception as e:
        print(f"Error updating classification: {e}")
        return False, str(e)


def clear_solution_classification(solution_id: str) -> bool:
    """
    Clears the classification for a solution.
    
    Args:
        solution_id: The string representation of the ObjectId
        
    Returns:
        True if update was successful, False otherwise
    """
    collection = get_collection()
    if collection is None:
        return False
    
    try:
        object_id = ObjectId(solution_id)
        
        update_data = {
            "$unset": {
                "classification": "",
                "classification_metadata": ""
            }
        }
        
        result = collection.update_one({"_id": object_id}, update_data)
        return result.modified_count > 0
    except Exception as e:
        print(f"Error clearing classification: {e}")
        return False


def get_all_data_sources() -> List[str]:
    """
    Retrieves all unique data sources from the collection.
    
    Returns:
        List of unique data source names
    """
    collection = get_collection()
    if collection is None:
        return []
    
    try:
        sources = collection.distinct("data_source")
        return sorted([s for s in sources if s])  # Filter out None/empty
    except Exception as e:
        print(f"Error retrieving data sources: {e}")
        return []


def get_classification_statistics() -> Dict[str, int]:
    """
    Gets classification statistics for the sidebar.
    
    Returns:
        Dictionary with statistics:
        - total: Total number of solutions
        - classified: Number of classified solutions
        - unclassified: Number of unclassified solutions
    """
    collection = get_collection()
    if collection is None:
        return {"total": 0, "classified": 0, "unclassified": 0}
    
    try:
        total = collection.count_documents({})
        classified = collection.count_documents({
            "classification": {"$exists": True, "$ne": None, "$ne": {}}
        })
        unclassified = total - classified
        
        return {
            "total": total,
            "classified": classified,
            "unclassified": unclassified
        }
    except Exception as e:
        print(f"Error getting statistics: {e}")
        return {"total": 0, "classified": 0, "unclassified": 0}


def get_solutions_by_classification_status(
    classified: bool = True,
    limit: int = 100
) -> List[Dict[str, Any]]:
    """
    Retrieves solutions based on their classification status.
    
    Args:
        classified: If True, returns classified solutions; 
                   if False, returns unclassified ones
        limit: Maximum number of results
        
    Returns:
        List of solution documents
    """
    collection = get_collection()
    if collection is None:
        return []
    
    try:
        if classified:
            query = {"classification": {"$exists": True, "$ne": None, "$ne": {}}}
        else:
            query = {
                "$or": [
                    {"classification": {"$exists": False}},
                    {"classification": None},
                    {"classification": {}}
                ]
            }
        
        cursor = collection.find(query).limit(limit)
        return list(cursor)
    except Exception as e:
        print(f"Error retrieving solutions: {e}")
        return []