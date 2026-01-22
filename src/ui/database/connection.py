import streamlit as st
from pymongo import MongoClient
from pymongo.database import Database
from pymongo.collection import Collection
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError
from typing import Optional
import os
import requests


# MongoDB connection settings
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
API_ENDPOINT= os.getenv("API_ENDPOINT", "http://localhost:8000")
DATABASE_NAME = "Extracted_Solutions"
COLLECTION_NAME = "Solutions"
STTS_COLLECTION_NAME = "Possible_STTs"


@st.cache_resource
def get_mongo_client() -> Optional[MongoClient]:
    """
    Creates and caches a MongoDB client connection.
    
    Uses Streamlit's cache_resource to maintain a single connection
    across reruns.
    
    Returns:
        MongoClient instance or None if connection fails
    """
    try:
        client = MongoClient(
            MONGO_URI,
            serverSelectionTimeoutMS=5000,
            connectTimeoutMS=5000
        )
        # Verify connection
        client.admin.command('ping')
        return client
    except (ConnectionFailure, ServerSelectionTimeoutError) as e:
        st.error(f"Failed to connect to MongoDB: {e}")
        return None


def get_database(database_name: Optional[str] = None) -> Optional[Database]:
    """
    Gets a MongoDB database instance.
    
    Args:
        database_name: Name of the database. Uses default if not provided.
        
    Returns:
        Database instance or None if connection fails
    """
    client = get_mongo_client()
    if client is None:
        return None
    
    db_name = database_name or DATABASE_NAME
    return client[db_name]


def get_collection(
    collection_name: Optional[str] = None,
    database_name: Optional[str] = None
) -> Optional[Collection]:
    """
    Gets a MongoDB collection instance.
    
    Args:
        collection_name: Name of the collection. Uses default if not provided.
        database_name: Name of the database. Uses default if not provided.
        
    Returns:
        Collection instance or None if connection fails
    """
    database = get_database(database_name)
    if database is None:
        return None
    
    coll_name = collection_name or COLLECTION_NAME
    return database[coll_name]


def close_connection() -> None:
    """
    Closes the MongoDB connection.
    
    Note: With st.cache_resource, the connection is typically
    managed automatically. Use this for explicit cleanup if needed.
    """
    client = get_mongo_client()
    if client:
        client.close()
        # Clear the cached resource
        get_mongo_client.clear()


def check_connection() -> bool:
    """
    Checks if the MongoDB connection is active.
    
    Returns:
        True if connected, False otherwise
    """
    client = get_mongo_client()
    if client is None:
        return False
    
    try:
        client.admin.command('ping')
        return True
    except Exception:
        return False
    

def check_api_connection() -> bool:
    """
    Check if the FastAPI backend is accessible.
    
    Returns:
        bool: True if API is reachable, False otherwise
    """
    try:
        response = requests.get(f"{API_ENDPOINT}/health", timeout=5)
        return response.status_code == 200
    except:
        return False