import streamlit as st
from typing import Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import components
from components import (
    render_search_form,
    render_search_results,
    render_json_viewer,
    render_solution_data,
    render_classification_form
)

# Import database functions
from database import (
    search_solutions,
    update_solution_classification,
    get_classification_statistics,
    check_connection
)

# Page configuration
st.set_page_config(
    page_title="STTs Classification Manager",
    page_icon="🏷️",
    layout="wide",
    initial_sidebar_state="expanded"
)


def init_session_state():
    """Initialize session state variables."""
    if "selected_solution" not in st.session_state:
        st.session_state["selected_solution"] = None
    if "search_results" not in st.session_state:
        st.session_state["search_results"] = []
    if "show_manual_form" not in st.session_state:
        st.session_state["show_manual_form"] = False
    if "classification_action" not in st.session_state:
        st.session_state["classification_action"] = None
    if 'data_source' not in st.session_state:
        st.session_state["data_source"] = None


def trigger_automatic_classification(document: dict) -> None:
    """
    Trigger automatic classification via API endpoint.
    
    TODO: Replace with actual API call
    
    Args:
        document: The solution document to classify
    """
    st.info(f"🤖 Triggering automatic classification for: {document.get('name')}")
    st.warning("API endpoint not yet implemented")
    # TODO: Implement API call
    # response = requests.post(f"{API_ENDPOINT}/classify", json={"id": document["_id"]})


def trigger_reclassification(document: dict) -> None:
    """
    Trigger re-classification via API endpoint.
    
    TODO: Replace with actual API call
    
    Args:
        document: The solution document to re-classify
    """
    st.info(f"🔄 Triggering re-classification for: {document.get('name')}")
    st.warning("API endpoint not yet implemented")
    # TODO: Implement API call
    # response = requests.post(f"{API_ENDPOINT}/reclassify", json={"id": document["_id"]})


def save_manual_classification(document: dict, classification_data: dict) -> None:
    """
    Save manual classification to MongoDB.
    
    Args:
        document: The solution document
        classification_data: The classification data to save
    """
    solution_id = str(document.get("_id"))
    
    success = update_solution_classification(
        solution_id=solution_id,
        classification_data=classification_data,
        classified_by="manual"
    )
    
    if success:
        st.success(f"✅ Classification saved for: {document.get('name')}")
        # Update the selected solution in session state
        document["classification"] = classification_data
        st.session_state["selected_solution"] = document
    else:
        st.error("❌ Failed to save classification. Please try again.")



def render_sidebar():
    """Render the sidebar with app information and controls."""
    with st.sidebar:
        st.title("🏷️ STTs Classification")
        st.markdown("---")
        
        # Connection status
        if check_connection():
            st.success("🟢 Connected to MongoDB")
        else:
            st.error("🔴 Disconnected from MongoDB")
        
        
        st.markdown("""
        ### About
        This application allows you to manage and classify 
        Smart Tourism Technologies (STTs) stored in MongoDB.
        
        ### Features
        - 🔍 Search solutions by name, source, and page
        - 📄 View solution documents as JSON
        - 🤖 Automatic classification via API
        - ✏️ Manual classification
        - 🔄 Re-classify existing entries
        """)
        
        st.markdown("---")
        
        # Statistics placeholder
        st.markdown("### Statistics")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Solutions", "---")
        with col2:
            st.metric("Classified", "---")
        
        st.markdown("---")
        
        # Clear selection button
        if st.button("🗑️ Clear Selection", use_container_width=True):
            st.session_state["selected_solution"] = None
            st.session_state["search_results"] = []
            st.session_state["show_manual_form"] = False
            st.session_state["data_source"] = None
            st.rerun()


def main():
    """Main application entry point."""
    init_session_state()
    render_sidebar()
    
    st.title("📊 Classification Management")
    
    # Search Section
    with st.container():
        name, data_source, page = render_search_form()
        st.session_state["data_source"] = data_source
        
        print(name, data_source, page)
        
        if name or data_source or page:
            # Perform search using database function
            results = search_solutions(
                name=name,
                data_source=data_source,
                page_number=page
            )
            # print(f"Found {len(results)} results")
            st.session_state["search_results"] = results
    
    # Results Section
    if st.session_state["search_results"]:
        st.markdown("---")
        
        from components.search import render_search_results
        selected = render_search_results(st.session_state["search_results"], st.session_state["data_source"])
        
        if selected:
            st.session_state["selected_solution"] = selected
    
    # Display selected solution
    if st.session_state["selected_solution"]:
        st.markdown("---")
        
        render_solution_data(st.session_state["selected_solution"], st.session_state["data_source"])
        
        render_json_viewer(st.session_state["selected_solution"])
        
        render_classification_form(
            document=st.session_state["selected_solution"],
            on_automatic_classify=trigger_automatic_classification,
            on_manual_classify=save_manual_classification,
            on_reclassify=trigger_reclassification
        )


if __name__ == "__main__":
    main()