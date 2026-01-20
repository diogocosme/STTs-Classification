import streamlit as st
from typing import Optional
from dotenv import load_dotenv
import os
import requests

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
    update_manual_classification,
    update_automatic_classification,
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

# API endpoint configuration
API_ENDPOINT = os.getenv("API_ENDPOINT", "http://localhost:8000")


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

def trigger_step_classification(document: dict, step: str) -> None:
    """
    Trigger classification for a specific step via API endpoint.
    
    Args:
        document: The solution document to classify
        step: The step to run ('step_1', 'step_2', or 'step_3')
    """
    # def _save_to_document_result(result: dict, step: str):
    #     if document.get(step, False) and "automatic" in document[step]:
    #         document[step]["automatic"].append(result)
    #         document[step]["valid_index"] = len(document[step]["automatic"]) - 1
    #     else:
    #         document[step]["automatic"] = [result]
    #         document[step]["valid_index"] = 0
    
    try:
        st.info(f"🤖 Running {step} classification for: {document.get('name')}")
        
        # Prepare request payload
        payload = {
            "solution_name": document.get("name", ""),
            "solution_description": document.get("description", "")
        }
        
        # Call the appropriate endpoint
        response = requests.post(
            f"{API_ENDPOINT}/classify/{step}",
            json=payload,
            timeout=60
        )
        
        if response.status_code == 200:
            result = response.json()
            st.success(f"✅ {step} classification completed!")
            
            # Display results based on step
            if step == "step_1":
                response_dict = {
                    "type": result.get("predicted_label"),
                    "trace_id": result.get("trace_id"),
                    "model_used": result.get("model_used")
                }
                st.json(response_dict)
                # _save_to_document_result(response_dict, step)
                    
                
            # elif step == "step_2":
            #!TODO: Implement Step 2 result 
            #     st.json({
            #         "possible_stts": result.get("possible_stts"),
            #         "trace_id": result.get("trace_id"),
            #         "model_used": result.get("model_used")
            #     })
            else:
                response_dict = result.get("predicted_classes")
                response_dict['trace_id'] = result.get("trace_id")
                response_dict['model_used'] = result.get("model_used")
                
                st.json(response_dict)
                # _save_to_document_result(response_dict, step)
            
            update_automatic_classification(
                solution_id=str(document.get("_id")), 
                classification_data=response_dict
            )
            # st.session_state["selected_solution"] = document
            
        else:
            st.error(f"❌ Classification failed with status code: {response.status_code}")
            st.error(f"Error: {response.text}")
            
    except requests.exceptions.Timeout:
        st.error("❌ Request timed out. Please try again.")
    except requests.exceptions.ConnectionError:
        st.error(f"❌ Could not connect to API at {API_ENDPOINT}")
    except Exception as e:
        st.error(f"❌ An error occurred: {str(e)}")


def save_manual_classification(document: dict, classification_data: dict) -> None:
    """
    Save manual classification to MongoDB.
    
    Args:
        document: The solution document
        classification_data: The classification data to save
    """
    solution_id = str(document.get("_id"))
    
    success, msg = update_manual_classification(
        solution_id=solution_id,
        classification_data=classification_data
    )
    
    if success:
        st.success(f"✅ Classification saved for: {document.get('name')}")
        # Update the selected solution in session state
        document["classification"] = classification_data
        st.session_state["selected_solution"] = document
    else:
        st.error("❌ Failed to save classification. Please try again. Error: " + msg)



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
            on_automatic_classify=lambda doc, step: trigger_step_classification(doc, step),
            on_manual_classify=lambda doc, classification_data: save_manual_classification(doc, classification_data)
        )


if __name__ == "__main__":
    main()