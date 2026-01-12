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


def render_classification_form(
    document: Optional[dict],
    on_automatic_classify: Optional[Callable] = None,
    on_manual_classify: Optional[Callable] = None,
    on_reclassify: Optional[Callable] = None
) -> Optional[dict]:
    """
    Renders the classification form for a solution.
    
    Args:
        document: The current solution document
        on_automatic_classify: Callback for automatic classification (API call)
        on_manual_classify: Callback for manual classification (internal function)
        on_reclassify: Callback for re-classification (API call)
        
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
            on_manual_classify
        )
    
    return None


def _render_manual_classification_form(
    document: dict,
    current_classification: dict,
    on_manual_classify: Optional[Callable] = None
) -> Optional[dict]:
    """
    Renders the manual classification input form.
    
    Args:
        document: The solution document
        current_classification: Existing classification data
        on_manual_classify: Callback for saving manual classification
        
    Returns:
        Classification data if submitted, None otherwise
    """
    st.write("### Manual Classification Form")
    
    with st.form(key="manual_classification_form"):
        classification_data = {}
        
        # First Context
        first_context = "Design, Management & Operations of Tourism Products"
        classification_data[first_context] = st.multiselect(
            first_context,
            options=CLASSIFICATION_CATEGORIES[first_context],
            default=current_classification.get(first_context, [])
        )
        
        # Second Context
        second_context = "Marketing"
        classification_data[second_context] = st.multiselect(
            second_context,
            options=CLASSIFICATION_CATEGORIES[second_context],
            default=current_classification.get(second_context, [])
        )
        
        # Third Context
        third_context = "Tourism Fruition"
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
        
        col1, col2 = st.columns(2)
        
        with col1:
            submitted = st.form_submit_button("💾 Save Classification", use_container_width=True, type="primary")
        
        with col2:
            cancelled = st.form_submit_button("❌ Cancel", use_container_width=True)
        
        if cancelled:
            st.session_state["show_manual_form"] = False
            st.rerun()
        
        if submitted:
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