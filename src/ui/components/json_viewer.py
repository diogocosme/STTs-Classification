import streamlit as st
import json
from typing import Any
from bson import ObjectId
from datetime import datetime
import pandas as pd


class MongoJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder for MongoDB documents."""
    
    def default(self, obj: Any) -> Any:
        if isinstance(obj, ObjectId):
            return str(obj)
        if isinstance(obj, datetime):
            return obj.isoformat()
        if isinstance(obj, bytes):
            return obj.decode('utf-8', errors='replace')
        return super().default(obj)
    
def _is_automatic_stts(step_1: dict) -> bool:
    """Check if automatic classification in Step 1 is STTs type."""
    if 'automatic' not in step_1:
        return False
    
    valid_index = step_1.get('valid_index', -1)
    if valid_index >= len(step_1['automatic']):
        return False
    
    return step_1['automatic'][valid_index].get("type", "") == "STTs"

def _build_columns(is_automatic_stts: bool, is_manual_stts: bool) -> list:
    """Build MultiIndex column structure based on classification type."""
    columns = [
        ("Basic Info", "Name"),
        ("Basic Info", "Data Source"),
        ("Automatic Status", "Step 1"),
    ]
    
    # Add Step 2 for automatic if STTs
    if is_automatic_stts:
        columns.append(("Automatic Status", "Step 2"))
    
    # Always add Step 3 for automatic
    columns.append(("Automatic Status", "Step 3"))
    
    # Add manual columns
    columns.append(("Manual Status", "Step 1"))
    
    # Add Step 2 for manual if STTs
    if is_manual_stts:
        columns.append(("Manual Status", "Step 2"))
    
    # Always add Step 3 for manual
    columns.append(("Manual Status", "Step 3"))
    
    return columns

def _get_status_indicator(status: bool) -> str:
    """Convert boolean status to emoji indicator."""
    return "✅" if status else "❌"

def _build_data_row(
    document: dict,
    data_source: str,
    step_1: dict,
    step_2: dict,
    taxonomy: dict,
    is_automatic_stts: bool,
    is_manual_stts: bool
) -> list:
    """Build data row with classification status indicators."""
    data_row = [
        document.get("name", "N/A"),
        data_source,
        _get_status_indicator(step_1.get("automatic", False)),
    ]
    
    # Add automatic Step 2 if STTs
    if is_automatic_stts:
        data_row.append(_get_status_indicator(step_2.get("automatic", False)))
    
    # Add automatic Step 3
    data_row.append(_get_status_indicator(taxonomy.get("automatic", False)))
    
    # Add manual Step 1
    data_row.append(_get_status_indicator(step_1.get("manual", False)))
    
    # Add manual Step 2 if STTs
    if is_manual_stts:
        data_row.append(_get_status_indicator(step_2.get("manual", False)))
    
    # Add manual Step 3
    data_row.append(_get_status_indicator(taxonomy.get("manual", False)))
    
    return data_row
    

def render_solution_data(document: dict, data_source: str) -> None:
    """
    Renders a MongoDB document as formatted JSON with classification status.
    
    Args:
        document: MongoDB document to display
        data_source: Source of the data (e.g., "MongoDB", "API")
    """
    if not document:
        st.info("No document to display. Please search for a solution first.")
        return
    
    st.subheader("📄 Solution Document")
    
    # Extract classification steps
    step_1 = document.get("step_1_classification", {})
    step_2 = document.get("step_2_classification", {})
    taxonomy = document.get("taxonomy", {})
    
    # Determine if Step 1 classification is STTs
    is_manual_stts = step_1.get("manual", {}).get("type", "") == "STTs"
    is_automatic_stts = _is_automatic_stts(step_1)
    
    with st.expander("View Solution Description", expanded=False):
        st.html(document.get("description", "No description available."))
    
    # Build table structure
    columns = _build_columns(is_automatic_stts, is_manual_stts)
    data_row = _build_data_row(
        document, 
        data_source, 
        step_1, 
        step_2, 
        taxonomy, 
        is_automatic_stts, 
        is_manual_stts
    ) 
    
    # Create and display DataFrame
    df = pd.DataFrame([data_row], columns=pd.MultiIndex.from_tuples(columns))
    st.dataframe(df, width="stretch", hide_index=True)
    
    
def render_json_viewer(document: dict) -> None:
    """
    Renders a MongoDB document as formatted JSON.
    
    Args:
        document: MongoDB document to display
    """
    try:
        json_str = json.dumps(document, indent=2, cls=MongoJSONEncoder)
    except Exception as e:
        st.error(f"Error serializing document: {e}")
        return
    
    col1, col2 = st.columns([4, 1])
    
    with col1:
        # Display JSON with syntax highlighting
        with st.expander("View Full JSON Document", expanded=False):
            st.code(json_str, language="json")
    
    # Download button for JSON
    with col2:
        st.download_button(
            label="📥 Download JSON",
            data=json_str,
            file_name=f"{document.get('name', 'solution')}_document.json",
            mime="application/json"
        )