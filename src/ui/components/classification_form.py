import streamlit as st
from typing import Callable
from enum import Enum


class ClassificationAction(Enum):
    """Enum for classification actions."""
    AUTOMATIC = "automatic"
    MANUAL = "manual"
    RECLASSIFY = "reclassify"


# Classification categories - adjust based on your actual schema
CLASSIFICATION_CATEGORIES = {
    "Design_Management_Operations": [
        "Design", "Deployment", "Operation", "Maintenance/Evolution"
    ],
    "Marketing": [
        "Pre-Consumption",
        "Consumption", 
        "Post-Consumption"
    ],
    "Tourism_Fruition": [
        "Fully Digital Experience",
        "Partial Digital Experience",
    ]
}

TYPES_OF_SOLUTIONS = ["STI", "STT", "STTs", "Consulting Service", "Unknown"]

def _get_last_step_1_classification(document: dict) -> str | None:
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
    step_1_manual = document.get("step_1_classification").get("manual", False)
    if step_1_manual:
        return step_1_manual.get("possible_stts", [])
    return []


def _render_previous_step_1_manual_classification(document: dict) -> dict:
    st.info("Step 1: Select the type of solution.")
    previous_type = ""
    was_manual_classified = False
    
    if document.get("step_1_classification", False):
        was_manual_classified = "manual" in document["step_1_classification"]
        previous_type = document["step_1_classification"]["manual"].get("type", "") if was_manual_classified else ""
                
    solution_type = st.selectbox(
        "Select Solution Type",
        options=["Not Selected"] + TYPES_OF_SOLUTIONS,
        index=_get_current_index(previous_type, TYPES_OF_SOLUTIONS)
    )
            
    previous_notes = document["step_1_classification"]["manual"].get("notes", "") if was_manual_classified else ""
            
    notes = st.text_area(
        "Additional Notes",
        value=previous_notes,
    )
        
    revised_by = st.text_input(
        "Revised By",
        value=document["step_1_classification"]["manual"].get("revised_by", "") if was_manual_classified else ""
    )
        
    return {
        "type": solution_type,
        "notes": notes,
        "revised_by": revised_by
    }


def _render_step_2_stt_management():
    """Renders the STT add/remove buttons outside the form."""
    cols = st.columns([1, 1, 1, 3])
    
    with cols[0]:
        if st.button("➕ Add STT", key="add_stt_btn"):
            st.session_state["step_2_entries"]["entries"].append({"name": "", "description": ""})
            st.rerun()
    
    with cols[1]:
        num_entries = len(st.session_state["step_2_entries"]["entries"])
        # Only show delete option if there's more than one entry
        if num_entries > 1:
            delete_idx = st.number_input(
                "STT # to delete",
                min_value=1,
                max_value=num_entries,
                value=1,
                step=1,
                key="delete_stt_idx"
            )
        else:
            delete_idx = None
            st.write("")  # Empty space for alignment
    
    with cols[2]:
        if num_entries > 1:
            if st.button("🗑️ Delete", key="delete_stt_btn"):
                # Convert 1-based index to 0-based
                idx_to_delete = int(delete_idx) - 1
                del st.session_state["step_2_entries"]["entries"][idx_to_delete]
                st.rerun()
    

def _render_step_2_form_inputs():
    """Renders the STT input fields inside the form."""
    for idx, entry in enumerate(st.session_state["step_2_entries"]["entries"]):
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
        
        if idx < len(st.session_state["step_2_entries"]["entries"]) - 1:
            st.divider()

    st.write(f"**Current STT count:** {len(st.session_state['step_2_entries']['entries'])}")
    
    notes = st.text_area(
        "Additional Notes",
        value=st.session_state["step_2_entries"]["notes"]
    )
        
    revised_by = st.text_input(
        "Revised By",
        value=st.session_state["step_2_entries"]["revised_by"]
    )
    
    st.session_state["step_2_entries"]["revised_by"] = revised_by
    st.session_state["step_2_entries"]["notes"] = notes

def _render_step_3_manual_form(manual_classification: dict) -> dict:
    classification_data = {}
        
    categories = list(CLASSIFICATION_CATEGORIES.keys())
    # First Context
    first_context = categories[0]
    classification_data[first_context] = st.multiselect(
        first_context,
        options=CLASSIFICATION_CATEGORIES[first_context],
        default=manual_classification.get(first_context, [])
    )
        
    # Second Context
    second_context = categories[1]
    classification_data[second_context] = st.multiselect(
        second_context,
        options=CLASSIFICATION_CATEGORIES[second_context],
        default=manual_classification.get(second_context, [])
    )
        
    # Third Context
    third_context = categories[2]
    classification_data[third_context] = st.multiselect(
        third_context,
        options=CLASSIFICATION_CATEGORIES[third_context],
        default=manual_classification.get(third_context, [])
    )
        
    # Additional notes
    notes = st.text_area(
        "Classification Notes",
        value=manual_classification.get("notes", ""),
        placeholder="Add any additional notes about this classification..."
    )
    
    revised_by = st.text_input(
        "Revised By",
        value=manual_classification.get("revised_by", "")    
    )

    return {
        **classification_data,
        "notes": notes,
        "revised_by": revised_by
    }


def _get_available_steps(document: dict) -> list:
    """
    Determines which steps are available based on the document's classification state.
    
    Args:
        document: The solution document following the MongoDB schema
        
    Returns:
        List of available step options
    """
    steps = ["Step 1: Type of Solution"]
    
    if "step_1_classification" in document and 'manual' in document["step_1_classification"]:
        step_1_type = document['step_1_classification']['manual']['type']
    else:
        step_1_type = ""
    
    if step_1_type == "STTs":
        steps.append("Step 2: Multiple Possible STTs")
    
    if step_1_type in ["Consulting Service", "STT"]:
        steps.append("Step 3: Taxonomy")
    
    return steps


def _initialize_step_2_entries(
    document: dict,
    fetch_stts_callback:  Callable[[list], list[dict]] | None = None
):
    """
    Initializes STT entries in session state by fetching from MongoDB if needed.
    
    Args:
        document: The solution document following the MongoDB schema
        fetch_stts_callback: Callback function that takes a list of ObjectIds 
                            and returns a list of STT documents with 'name' and 'description'
    """
    def _error_response():
        st.session_state["step_2_entries"] = {"entries": [{"name": "", "description": ""}], "notes": "", "revised_by": ""}
    
    if "step_2_entries" not in st.session_state:
        possible_stts = _get_manual_possible_stt_ids(document)
        
        if possible_stts and fetch_stts_callback:
            # Fetch STT documents from MongoDB using the callback
            try:
                fetched_stts = fetch_stts_callback(possible_stts.get("entries", []))
                if fetched_stts:
                    st.session_state["step_2_entries"] = {
                        'entries': [
                            {
                                "_id": stt.get("_id", ""),
                                "name": stt.get("name", ""), 
                                "description": stt.get("description", "")
                            } 
                            for stt in fetched_stts
                        ],
                        'notes': possible_stts.get("notes", ""),
                        'revised_by': possible_stts.get("revised_by", "") 
                    }
                    
                else:
                    _error_response()
            except Exception as e:
                st.warning(f"Could not fetch existing STTs: {e}")
                _error_response()
        else:
            _error_response()


def _render_manual_classification_form(
    document: dict,
    on_manual_classify: Callable | None = None, # the `| None` is only to make it explicit is a function but it can be None. Without that we are saying that is a function that is None by default, which does not makes sense
    fetch_stts_callback: Callable[[list], list[dict]] | None = None
) -> dict | None:
    """
    Renders the manual classification input form.
    
    Args:
        document: The solution document
        on_manual_classify: Callback for saving manual classification
        fetch_stts_callback: Callback to fetch STT documents by ObjectIds from MongoDB
        
    Returns:
        Classification data if submitted, None otherwise
    """
    # Get available steps based on document state
    available_steps = _get_available_steps(document)
    
    if "Step 2: Multiple Possible STTs" in available_steps:
        # Retrieve STT entries if any
        _initialize_step_2_entries(document, fetch_stts_callback)
            
    # Track which step is active
    if "manual_form_step" not in st.session_state:
        st.session_state["manual_form_step"] = 1
    
    # Step selector
    selected_step = st.radio(
        "Select Step",
        options=available_steps,
        index=st.session_state["manual_form_step"] - 1,
        horizontal=True,
        key="step_selector"
    )
    st.session_state["manual_form_step"] = available_steps.index(selected_step) + 1
    
    st.divider()
    
    # Render STT management buttons OUTSIDE the form for Step 2
    if st.session_state["manual_form_step"] == 2:
        st.write("### Manage STT Entries")
        _render_step_2_stt_management() 
        st.divider()
    
    with st.form(key="manual_classification_form"):
        classification_data = {}
        
        if st.session_state["manual_form_step"] == 1:
            classification_data["step_1_classification"] = _render_previous_step_1_manual_classification(document)
            
        elif st.session_state["manual_form_step"] == 2:
            _render_step_2_form_inputs()
            classification_data["step_2_classification"] = st.session_state["step_2_entries"]
            
        else:
            manual_classification = document.get("taxonomy", {}).get("manual", {}) if document.get("taxonomy", False) else {}
            classification_data['taxonomy'] = _render_step_3_manual_form(manual_classification)
        
        # Form buttons outside tabs but inside form
        st.divider()
        
        col1, col2 = st.columns(2)
        with col1:
            submitted = st.form_submit_button(
                "💾 Save Classification", 
                width="stretch", 
                type="primary"
            )
            
        with col2:
            cancelled = st.form_submit_button(
                "❌ Cancel", 
                width="stretch"
            )
            
        if cancelled:
            st.session_state["show_manual_form"] = False
            if "step_2_entries" in st.session_state:
                del st.session_state["step_2_entries"]
            if "manual_form_step" in st.session_state:
                del st.session_state["manual_form_step"]
            st.rerun()
        
        if submitted and any([value.get("revised_by", "") == "" for _, value in classification_data.items()]):
            st.error("Please provide your name in the 'Revised By' field.")
            return None
        elif submitted:

            # Clean up "Not Selected" values
            cleaned_data = {
                k: v for k, v in classification_data.items() 
                if v and v != "Not Selected"
            }
                
            if not cleaned_data or (len(cleaned_data) == 1 and "notes" in cleaned_data):
                st.error("Please select at least one classification category.")
                return None
                
            if "step_2_entries" in st.session_state:
                del st.session_state["step_2_entries"]
                
            if on_manual_classify:
                on_manual_classify(document, cleaned_data)
                
            st.session_state["show_manual_form"] = False
            
            return cleaned_data
    
    return None


def _get_current_index(current_value: str | None, options: list) -> int:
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


def _render_automatic_classification(document: dict):
    st.write("### Automatic Classification")
    current_classification = document['taxonomy']['automatic']
    index = st.selectbox("Choose Iteration", options=[idx for idx in range(len(current_classification))], index=0)
            
    with st.expander("View Current Classification", expanded=True):
        for key, value in current_classification[index].items():
            st.write(f"**{key.replace('_', ' ').title()}:** {value}")
                
                
def _render_manual_classification(document: dict):
    if "current_classification" not in st.session_state:
        st.session_state["current_classification"] = {}
        
    st.write("### Manual Classification")
    current_classification = document['taxonomy']['manual']
    st.session_state["current_classification"] = current_classification
            
    with st.expander("View Current Classification", expanded=True):
        for key, value in current_classification.items():
            st.write(f"**{key.replace('_', ' ').title()}:** {value}")


def render_classification_form(
    document: dict | None,
    on_automatic_classify: Callable | None = None,
    on_manual_classify: Callable | None = None,
    fetch_stts_callback: Callable[[list], list[dict]] | None = None
) -> dict | None:
    """
    Renders the classification form for a solution.
    
    Args:
        document: The current solution document
        on_automatic_classify: Callback for automatic classification (API call)
        on_manual_classify: Callback for manual classification (internal function)
        fetch_stts_callback: Callback to fetch STT documents by ObjectIds from MongoDB.
                            Should accept List[ObjectId] and return List[dict] with 
                            'name' and 'description' fields.
        
    Returns:
        Classification data if manual classification submitted, None otherwise
    """
    if not document:
        st.info("Please search and select a solution first.")
        return None
    
    st.subheader("🏷️ Step 3 Classification")
    
    is_automatic_classified = False
    
    # Get current classification if exists
    if 'taxonomy' in document and 'manual' in document['taxonomy'] and 'automatic' in document['taxonomy']:
        col1, col2 = st.columns([1, 1])
        with col1:
            _render_automatic_classification(document)
            is_automatic_classified = True
        with col2:
            _render_manual_classification(document)
    elif 'taxonomy' in document and 'automatic' in document['taxonomy']:
        _render_automatic_classification(document)
        is_automatic_classified = True
    elif 'taxonomy' in document and 'manual' in document['taxonomy']:
        _render_manual_classification(document)
            
    
    # Display current classification status
    if not is_automatic_classified:
        st.warning("This solution has not been classified by a language model yet.")
    
    st.divider()
    
    # Action buttons
    st.write("### Classification Actions")
    
    # Initialize step selection in session state
    if "selected_classification_step" not in st.session_state:
        st.session_state["selected_classification_step"] = "step_1"
        
    # Step selector for automatic classification
    col_step, _ = st.columns([2, 1])
    with col_step:
        st.write("**Select Classification Step:**")
        selected_step = st.radio(
            "Choose which step to execute",
            options=["Step 1: Type Classification", "Step 2: Possible STTs", "Step 3: Taxonomy"],
            index=["step_1", "step_2", "step_3"].index(st.session_state["selected_classification_step"]),
            horizontal=True,
            key="step_radio",
            label_visibility="collapsed"
        )
        
        # Map selection to step key
        step_map = {
            "Step 1: Type Classification": "step_1",
            "Step 2: Possible STTs": "step_2",
            "Step 3: Taxonomy": "step_3"
        }
        st.session_state["selected_classification_step"] = step_map[selected_step]
    

    if is_automatic_classified:
        if st.button("🔄 Re-classify (API)", width="stretch", type="secondary"):
            # st.session_state["classification_action"] = ClassificationAction.RECLASSIFY
            if on_automatic_classify:
                on_automatic_classify(document, st.session_state["selected_classification_step"])
    else:
        if st.button("🤖 Automatic Classification (API)", width="stretch", type="primary"):
            # st.session_state["classification_action"] = ClassificationAction.AUTOMATIC
            if on_automatic_classify:
                on_automatic_classify(document, st.session_state["selected_classification_step"])
    st.divider()
    
    st.write("### Manual Classification Form")
    
    if st.button("✏️ Manual Classification", width="stretch", type="secondary"):
        st.session_state["show_manual_form"] = True
    
    # Manual classification form
    if st.session_state.get("show_manual_form", False):
        st.divider()
        return _render_manual_classification_form(
            document=document, 
            on_manual_classify=on_manual_classify,
            fetch_stts_callback=fetch_stts_callback
        )
    
    return None


