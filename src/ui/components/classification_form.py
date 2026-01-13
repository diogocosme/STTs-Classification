import streamlit as st
from typing import Optional, Callable
from enum import Enum


class ClassificationAction(Enum):
    """Enum for classification actions."""
    AUTOMATIC = "automatic"
    MANUAL = "manual"
    RECLASSIFY = "reclassify"


# Classification categories - adjust based on your actual schema
CLASSIFICATION_CATEGORIES = {
    "Design, Management & Operations of Tourism Products": [
        "Design", "Deployment", "Operation", "Maintenance/Evolution"
    ],
    "Marketing": [
        "Pre-Consumption",
        "Consumption", 
        "Post-Consumption"
    ],
    "Tourism Fruition": [
        "Fully Digital Experience",
        "Partial Digital Experience",
    ]
}

TYPES_OF_SOLUTIONS = ["STI", "STT", "STTs", "Consulting Service", "Unknown", "error"]

def _get_last_step_1_classification(document: dict) -> Optional[str]:
    """
    Gets the last step_1_classification type from the document.
    
    Args:
        document: The solution document following the MongoDB schema
        
    Returns:
        The type string from the last classification, or None if not available
    """
    step_1_history = document.get("step_1_classification", [])
    if step_1_history and len(step_1_history) > 0:
        last_classification = step_1_history[-1]
        return last_classification.get("type")
    return None

def _get_manual_revision(document: dict) -> dict:
    """
    Gets the manual_revision data from the document.
    
    Args:
        document: The solution document following the MongoDB schema
        
    Returns:
        The manual_revision dict, or empty dict if not available
    """
    return document.get("manual_revision", {})


def _get_manual_possible_stt_ids(document: dict) -> list:
    """
    Gets the possible_stts ObjectIds from the last step_1_classification.
    
    Args:
        document: The solution document following the MongoDB schema
        
    Returns:
        List of ObjectIds, or empty list if not available
    """
    step_1_history = document.get("manual_revision", [])
    if step_1_history and len(step_1_history) > 0:
        last_classification = step_1_history[-1]
        return last_classification.get("possible_stts", [])
    return []


def _render_step_2_stt_management():
    """Renders the STT add/remove buttons outside the form."""
    st.info("Step 2: Indicate the name and description of each possible STT.")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        if st.button("➕ Add Another STT", use_container_width=True):
            st.session_state["stt_entries"].append({"name": "", "description": ""})
            st.rerun()
    
    with col2:
        if len(st.session_state["stt_entries"]) > 1:
            if st.button("🗑️ Remove Last STT", use_container_width=True):
                st.session_state["stt_entries"].pop()
                st.rerun()
    
    st.write(f"**Current STT count:** {len(st.session_state['stt_entries'])}")
    st.divider()
    

def _render_step_2_form_inputs():
    """Renders the STT input fields inside the form."""
    for idx, entry in enumerate(st.session_state["stt_entries"]):
        st.write(f"**STT #{idx + 1}**")
        
        # Use session state keys that persist the values
        name_key = f"stt_name_{idx}"
        desc_key = f"stt_desc_{idx}"
        
        entry["name"] = st.text_input(
            "STT Name",
            value=entry.get("name", ""),
            key=name_key,
            placeholder="Enter STT name..."
        )
        
        entry["description"] = st.text_area(
            "STT Description",
            value=entry.get("description", ""),
            key=desc_key,
            placeholder="Enter STT description...",
            height=100
        )
        
        if idx < len(st.session_state["stt_entries"]) - 1:
            st.divider()
            

def _render_step_3_manual_form(current_classification: dict) -> dict:
    classification_data = {}
        
    categories = list(CLASSIFICATION_CATEGORIES.keys())
    # First Context
    first_context = categories[0]
    classification_data[first_context] = st.multiselect(
        first_context,
        options=CLASSIFICATION_CATEGORIES[first_context],
        default=current_classification.get(first_context, [])
    )
        
    # Second Context
    second_context = categories[1]
    classification_data[second_context] = st.multiselect(
        second_context,
        options=CLASSIFICATION_CATEGORIES[second_context],
        default=current_classification.get(second_context, [])
    )
        
    # Third Context
    third_context = categories[2]
    classification_data[third_context] = st.multiselect(
        third_context,
        options=CLASSIFICATION_CATEGORIES[third_context],
        default=current_classification.get(third_context, [])
    )
        
    # Additional notes
    classification_data["notes"] = st.text_area(
        "Classification Notes",
        value=current_classification.get("notes", ""),
        placeholder="Add any additional notes about this classification..."
    )
    
    return classification_data


def _get_available_steps(document: dict) -> list:
    """
    Determines which steps are available based on the document's classification state.
    
    Args:
        document: The solution document following the MongoDB schema
        
    Returns:
        List of available step options
    """
    steps = ["Step 1: Type of Solution"]
    
    # Step 2 is only available if last step_1_classification is "STTs"
    last_step_1_type = document["manual_revision"]["step_1_type"] if "manual_revision" in document and "step_1_type" in document["manual_revision"] else ""
    
    if last_step_1_type == "STTs":
        steps.append("Step 2: Multiple Possible STTs")
    
    # Step 3 (Taxonomy) is always available
    steps.append("Step 3: Taxonomy")
    
    return steps


def _initialize_stt_entries(
    document: dict,
    fetch_stts_callback: Optional[Callable[[List], List[dict]]] = None
):
    """
    Initializes STT entries in session state by fetching from MongoDB if needed.
    
    Args:
        document: The solution document following the MongoDB schema
        fetch_stts_callback: Callback function that takes a list of ObjectIds 
                            and returns a list of STT documents with 'name' and 'description'
    """
    if "stt_entries" not in st.session_state:
        stt_ids = _get_manual_possible_stt_ids(document)
        
        if stt_ids and fetch_stts_callback:
            # Fetch STT documents from MongoDB using the callback
            try:
                fetched_stts = fetch_stts_callback(stt_ids)
                if fetched_stts:
                    st.session_state["stt_entries"] = [
                        {
                            "id": str(stt.get("_id", "")),
                            "name": stt.get("name", ""), 
                            "description": stt.get("description", "")
                        } 
                        for stt in fetched_stts
                    ]
                else:
                    st.session_state["stt_entries"] = [{"name": "", "description": ""}]
            except Exception as e:
                st.warning(f"Could not fetch existing STTs: {e}")
                st.session_state["stt_entries"] = [{"name": "", "description": ""}]
        else:
            st.session_state["stt_entries"] = [{"name": "", "description": ""}]


def _render_manual_classification_form(
    document: dict,
    current_classification: dict,
    on_manual_classify: Optional[Callable] = None,
    fetch_stts_callback: Optional[Callable[[List], List[dict]]] = None
) -> Optional[dict]:
    """
    Renders the manual classification input form.
    
    Args:
        document: The solution document
        current_classification: Existing classification data
        on_manual_classify: Callback for saving manual classification
        fetch_stts_callback: Callback to fetch STT documents by ObjectIds from MongoDB
        
    Returns:
        Classification data if submitted, None otherwise
    """
    st.write("### Manual Classification Form")
    
    # Get available steps based on document state
    available_steps = _get_available_steps(document)
    
    # Initialize STT entries in session state (only if Step 2 is available)
    if "Step 2: Multiple Possible STTs" in available_steps:
        _initialize_stt_entries(document, fetch_stts_callback)

            
    # Track which step is active
    if "manual_form_step" not in st.session_state:
        st.session_state["manual_form_step"] = 1
    
    # Step selector
    step_options = ["Step 1: Type of Solution", "Step 2: Multiple Possible STTs", "Step 3: Taxonomy"]
    selected_step = st.radio(
        "Select Step",
        options=step_options,
        index=st.session_state["manual_form_step"] - 1,
        horizontal=True,
        key="step_selector"
    )
    st.session_state["manual_form_step"] = step_options.index(selected_step) + 1
    
    st.divider()
    
    # Render STT management buttons OUTSIDE the form (only for step 2)
    if st.session_state["manual_form_step"] == 2:
        _render_step_2_stt_management()
    
    with st.form(key="manual_classification_form"):
        classification_data = {}
        
        if st.session_state["manual_form_step"] == 1:
            st.info("Step 1: Select the type of solution.")
            solution_type = st.selectbox(
                "Select Solution Type",
                options=["Not Selected"] + TYPES_OF_SOLUTIONS,
                index=_get_current_index(current_classification.get("step_1_classification"), TYPES_OF_SOLUTIONS)
            )
            classification_data["step_1_manual"] = solution_type 
            
        elif st.session_state["manual_form_step"] == 2:
            _render_step_2_form_inputs()
            classification_data["stts"] = st.session_state["stt_entries"]
            
        else:
            step3_data = _render_step_3_manual_form(current_classification)
            classification_data.update(step3_data)
        
        # Form buttons outside tabs but inside form
        st.divider()
        col1, col2 = st.columns(2)
            
        with col1:
            submitted = st.form_submit_button(
                "💾 Save Classification", 
                use_container_width=True, 
                type="primary"
            )
            
        with col2:
            cancelled = st.form_submit_button(
                "❌ Cancel", 
                use_container_width=True
            )
            
        if cancelled:
            st.session_state["show_manual_form"] = False
            if "stt_entries" in st.session_state:
                del st.session_state["stt_entries"]
            if "manual_form_step" in st.session_state:
                del st.session_state["manual_form_step"]
            st.rerun()
            
        if submitted:
            # Gather all data from session state for complete submission
            full_classification_data = {
                "solution_type": current_classification.get("solution_type", "Not Selected"),
                "stts": st.session_state.get("stt_entries", []),
            }
            full_classification_data.update(classification_data)
            # Clean up "Not Selected" values
            cleaned_data = {
                k: v for k, v in classification_data.items() 
                if v and v != "Not Selected"
            }
                
            if not cleaned_data or (len(cleaned_data) == 1 and "notes" in cleaned_data):
                st.error("Please select at least one classification category.")
                return None
                
            st.success("Classification saved successfully!")
            st.session_state["show_manual_form"] = False
            if "stt_entries" in st.session_state:
                del st.session_state["stt_entries"]
                
            if on_manual_classify:
                on_manual_classify(document, cleaned_data)
                
            return cleaned_data
    
    return None


def _get_current_index(current_value: Optional[str], options: list) -> int:
    """
    Gets the index for a selectbox based on current value.
    
    Args:
        current_value: Current classification value
        options: List of options (without "Not Selected")
        
    Returns:
        Index for the selectbox (0 if not found)
    """
    if current_value and current_value in options:
        return options.index(current_value) + 1  # +1 for "Not Selected"
    return 0


def render_classification_form(
    document: Optional[dict],
    on_automatic_classify: Optional[Callable] = None,
    on_manual_classify: Optional[Callable] = None,
    on_reclassify: Optional[Callable] = None,
    fetch_stts_callback: Optional[Callable[[List], List[dict]]] = None
) -> Optional[dict]:
    """
    Renders the classification form for a solution.
    
    Args:
        document: The current solution document
        on_automatic_classify: Callback for automatic classification (API call)
        on_manual_classify: Callback for manual classification (internal function)
        on_reclassify: Callback for re-classification (API call)
        fetch_stts_callback: Callback to fetch STT documents by ObjectIds from MongoDB.
                            Should accept List[ObjectId] and return List[dict] with 
                            'name' and 'description' fields.
        
    Returns:
        Classification data if manual classification submitted, None otherwise
    """
    if not document:
        st.info("Please search and select a solution first.")
        return None
    
    st.subheader("🏷️ Classification")
    
    # Get current classification if exists
    current_classification = document.get("classification", {})
    is_classified = bool(current_classification)
    
    # Display current classification status
    if is_classified:
        col1, col2 = st.columns([1, 3])
        with col1:
            st.success("This solution is already classified.")
        with col2.expander("View Current Classification"):
            for key, value in current_classification.items():
                st.write(f"**{key.replace('_', ' ').title()}:** {value}")
    else:
        st.warning("This solution has not been classified yet.")
    
    st.divider()
    
    # Action buttons
    st.write("### Classification Actions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if is_classified:
            if st.button("🔄 Re-classify (API)", use_container_width=True, type="secondary"):
                st.session_state["classification_action"] = ClassificationAction.RECLASSIFY
                st.info("Re-classification will be triggered via API endpoint.")
                if on_reclassify:
                    on_reclassify(document)
        else:
            if st.button("🤖 Automatic Classification (API)", use_container_width=True, type="primary"):
                st.session_state["classification_action"] = ClassificationAction.AUTOMATIC
                st.info("Automatic classification will be triggered via API endpoint.")
                if on_automatic_classify:
                    on_automatic_classify(document)
    
    with col2:
        if st.button("✏️ Manual Classification", use_container_width=True, type="secondary"):
            st.session_state["show_manual_form"] = True
    
    # Manual classification form
    if st.session_state.get("show_manual_form", False):
        st.divider()
        return _render_manual_classification_form(
            document, 
            current_classification,
            on_manual_classify,
            fetch_stts_callback
        )
    
    return None


