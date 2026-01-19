import streamlit as st
import json
from typing import Any
from bson import ObjectId
from datetime import datetime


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
    

def render_solution_data(document: dict, data_source: str) -> None:
    """
    Renders a MongoDB document as formatted JSON.
    
    Args:
        document: MongoDB document to display
    """
    if not document:
        st.info("No document to display. Please search for a solution first.")
        return
    
    st.subheader("📄 Solution Document")
    
    #!TODO: Divide this by steps
    
    # Display document metadata
    table_data = {
        "Name": [document.get("name", "N/A")],
        "Data Source": [data_source],
        "Automatic Status": ["✅ Classified" if document.get("taxonomy") and document['taxonomy'].get("automatic") else "❌ Not Classified"],
        "Manual Status": ["✅ Classified" if document.get("taxonomy") and document['taxonomy'].get("manual") else "❌ Not Classified"]
    }
    st.table(table_data, border="horizontal")
    
    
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