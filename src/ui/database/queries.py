from typing import Optional, List, Dict, Any, Tuple
from bson import ObjectId
from datetime import datetime, timezone
from .connection import get_collection, STTS_COLLECTION_NAME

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

def _add_new_possible_stts(parent_id: ObjectId, source_catalog_id: ObjectId, producer_id: ObjectId, new_possible_stts: list[dict[str, Any]], revised_by: str) -> list[ObjectId]:
    """
    Adds new possible STTs to the database and returns their ObjectIds.
    
    Args:
        parent_id: The ObjectId of the parent solution as a string
        source_catalog_id: The ObjectId of the source catalog
        producer_id: The ObjectId of the producer
        revised_by: Username of the person revising
        new_stts: List of new possible STTs to add
    Returns:
        List of ObjectIds for the newly added possible STTs
    """
    collection = get_collection(STTS_COLLECTION_NAME)
    
    if collection is None:
        return []
    
    entries = []
    for possible_stt in new_possible_stts:
        entry = {
            'name': possible_stt['name'],
            'description': possible_stt['description'],
            'producer_id': producer_id,
            'source_catalog_id': source_catalog_id,
            'step_2_classification': {
                'manual': {
                    'parent_id': parent_id,
                    'revised_by': revised_by,
                    'timestamp': datetime.now(timezone.utc)
                }
            }
        }
        entries.append(entry)
    
    try:
        result = collection.insert_many(entries)
        return result.inserted_ids
    except Exception as e:
        print(f"Error adding new possible STTs: {e}")
        return []
    
def _update_possible_stt(update_data: dict[str, Any]) -> bool:
    """
    Updates an existing possible STT document.
    
    Args:
        possible_stt_id: The ObjectId of the possible STT to update
        update_data: Dictionary of fields to update
        
    Returns:
        True if update was successful, False otherwise
    """
    collection = get_collection(STTS_COLLECTION_NAME)
    
    if collection is None:
        return False
    
    try:
        set_updates = {
            'name': update_data.get('name'),
            'description': update_data.get('description'),
            "step_2_classification.manual.revised_by": update_data.get('revised_by'),
            "step_2_classification.manual.timestamp": datetime.now(timezone.utc)
        }
        
        result = collection.update_one(
            {"_id": update_data['_id']},
            {"$set": set_updates}
        )
        return result.modified_count > 0
    except Exception as e:
        print(f"Error updating possible STT: {e}")
        return False
    
def _update_step_2_manual_classification(document: dict, step_2: dict) -> dict[str, Any]:
    possible_stts_update, possible_stts_new = [], []
                
    for possible_stt in step_2['entries']:
        possible_stts_update.append(possible_stt) if "_id" in possible_stt else possible_stts_new.append(possible_stt)
                
    possible_stts_ids = [ps['_id'] for ps in possible_stts_update]
            
    if possible_stts_new:
        new_ids = _add_new_possible_stts(
            parent_id=document.get("_id"),
            source_catalog_id=document.get("source_catalog_id"),
            producer_id=document.get("producer_id"),
            new_possible_stts=possible_stts_new,
            revised_by=step_2.get("revised_by", "")
        )
        possible_stts_ids.extend(new_ids)
                
    if possible_stts_update:
        [_update_possible_stt(ps) for ps in possible_stts_update]
                    
    return {
        'entries': possible_stts_ids,
        'notes': step_2.get("notes", ""),
        'revised_by': step_2.get("revised_by", ""),
        'timestamp': datetime.now(timezone.utc)
    }
    
    
def _update_parent_id_possible_stts(solution: dict[str, Any], inserted_ids: list[ObjectId]) -> dict:
    """
    Updates the step_1_classification.automatic.possible_stts array field for newly created possible STTs.
    
    Args:
        solution: The parent solution document
        inserted_ids: List of ObjectIds for the newly created possible STTs
    """
    collection = get_collection()
    if collection is None:
        return
    
    try:
        step_1_valid_index = len(solution.get("step_1_classification", {}).get("automatic", [])) - 1
        result = collection.find_one_and_update(
            {"_id": solution.get("_id")},
            {
                "$set": {
                    f"step_1_classification.automatic.{step_1_valid_index}.valid_index_step_2": -1
                },
                "$push": {
                    f"step_1_classification.automatic.{step_1_valid_index}.possible_stts": inserted_ids
                } 
            }   
        )
        return result
    except Exception as e:
        print(f"Error updating parent_id for possible STTs: {e}")
        return {}
    
    
def _generate_new_entries(solution: dict[str, Any], classification_data: dict[str, Any]) -> bool:
    """
    Generates new entries for possible STTs
    
    Args:
        solution: The parent solution document
        classification_data: The classification data containing possible STTs
    """
    collection = get_collection(STTS_COLLECTION_NAME)
    if collection is None:
        return
    
    parent_id = solution.get("_id")
    
    new_possible_stts = []
    for possible_stt in classification_data.get('possible_stts', []):
        new_possible_stts.append({
            'name': possible_stt['name'],
            'description': possible_stt['description'],
            'source_catalog_id': solution.get("source_catalog_id"),
            'producer_id': solution.get("producer_id"),
            'step_2_classification': {
                'automatic': {
                    'parent_id': parent_id,
                    'trace_id': classification_data.get("trace_id", ""),
                    'model_used': classification_data.get("model_used", ""),
                }
            }
        })
    
    inserted_ids = collection.insert_many(new_possible_stts).inserted_ids
    result = _update_parent_id_possible_stts(solution, inserted_ids)
    
    return result != {}


def search_solutions(
    name: str,
    data_source: str,
    page_number: Optional[int] = None,
    limit: int = 5
) -> list[dict[str, Any]]:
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
    

def get_possible_stts_by_ids(ids: list[str]) -> Optional[list[Dict[str, Any]]]:
    """
    Retrieves multiple solutions by their MongoDB ObjectIds.
    
    Args:
        ids: A list of string representations of the ObjectIds
        
    Returns:
        List of solution documents or None if not found
    """
    collection = get_collection("Possible_STTs")
    if collection is None:
        return None
    
    try:
        object_ids = [ObjectId(id_str) for id_str in ids]
        return collection.find({"_id": {"$in": object_ids}}).to_list()
    except Exception as e:
        print(f"Error retrieving solution: {e}")
        return None
    

def update_automatic_classification(
    solution: dict,
    classification_data: Dict[str, Any],
    step: str
) -> Tuple[bool, Optional[str]]:

    collection = get_collection()
    if collection is None:
        return False, "Collection not found"
    
    try:
        if "step_2" == step:
            was_modified = _generate_new_entries(solution, classification_data)
            return was_modified, "Success"
        
        object_id = solution["_id"]

        push_updates = {}
        set_updates = {}

        field_name = ""

        if "step_1" == step:
            field_name = "step_1_classification"
        elif "step_3" == step:
            field_name = "taxonomy"
        else:
            raise ValueError("No valid classification data provided.")
            
        push_updates[f"{field_name}.automatic"] = classification_data
        set_updates[f"{field_name}.valid_index"] = -1
        
        result = collection.update_one({"_id": object_id}, {"$set": set_updates, "$push": push_updates})
        return result.modified_count > 0, "Success"
    except Exception as e:
        print(f"Error updating classification: {e}")
        return False, str(e)


def update_manual_classification(
    document: dict[str, Any],
    classification_data: dict[str, Any]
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
        set_updates = {}
        
        metadata = {
            "timestamp": datetime.now(timezone.utc)
        }
        
        if step_1:= classification_data.get("step_1_classification", False):
            field_name = "step_1_classification.manual"
            set_updates[field_name] = step_1
            set_updates[field_name].update(metadata)
            
        elif step_2:= classification_data.get("step_2_classification", False):
            set_updates['step_1_classification.manual.possible_stts'] = _update_step_2_manual_classification(document, step_2)
                
        elif taxonomy:= classification_data.get("taxonomy", False):
            field_name = "taxonomy.manual"
            set_updates[field_name] = taxonomy
            set_updates[field_name].update(metadata)
        
        else:
            raise ValueError("No valid classification data provided.")
            
        updates = {"$set": set_updates}                    
        result = collection.update_one({"_id": document.get("_id")}, updates)
            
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