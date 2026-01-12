import streamlit as st
from typing import Optional, Tuple

# Data sources available in the system
DATA_SOURCES = [
    "SEGITTUR-2022",
    "SEGITTUR-2023",
    "ADESTIC-V1",
    "ADESTIC-V2"
]


def render_search_form() -> Tuple[Optional[str], Optional[str], Optional[int]]:
    """
    Renders the search form for finding solutions.
    
    Returns:
        Tuple containing (solution_name, data_source, page_number)
        Any value can be None if not provided.
    """
    st.subheader("🔍 Search Solution")
    
    with st.form(key="search_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            solution_name = st.text_input(
                "Solution Name",
                placeholder="Enter solution name...",
                help="Search for a solution by its name"
            )
        
        with col2:
            sub_col1, sub_col2 = col2.columns(2)
            data_source = sub_col1.selectbox(
                "Data Source",
                options=["All"] + DATA_SOURCES,
                index=0,
                help="Filter by data source"
            )
        
            page_number = sub_col2.number_input(
                "Page Number (Optional)",
                min_value=1,
                value=None,
                step=1,
                help="Optional: Filter by specific page number"
            )
        
        submitted = st.form_submit_button("🔎 Search", use_container_width=True)
    
    if submitted:
        # Process form values
        name = solution_name.strip() if solution_name else None
        source = data_source if data_source != "All" else None
        page = int(page_number) if page_number else None
        
        return name, source, page
    
    return None, None, None


def render_search_results(results: list, data_source: str) -> Optional[dict]:
    """
    Renders search results and allows user to select one.
    
    Args:
        results: List of solution documents from MongoDB
        
    Returns:
        Selected solution document or None
    """
    if not results:
        st.warning("No solutions found matching your criteria.")
        return None
    
    # st.success(f"Found {len(results)} solution(s)")
    
    # Create a selection list
    options = {
        f"{r.get('name', 'Unknown')} ({data_source})": r 
        for r in results
    }
    
    selected_label = st.selectbox(
        "Select a solution to view:",
        options=list(options.keys())
    )
    
    if selected_label:
        return options[selected_label]
    
    return None