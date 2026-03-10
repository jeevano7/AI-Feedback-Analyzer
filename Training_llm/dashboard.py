# filename: 5_dashboard.py (Version 3.0 - Memory-Efficient Mini-Batching)

import streamlit as st
import pandas as pd
from model_inference import FeedbackAnalyzer

# --- Page Configuration ---
st.set_page_config(
    page_title="AI Feedback Analyzer", page_icon="🤖", layout="wide", initial_sidebar_state="expanded"
)

# --- Model Loading ---
@st.cache_resource
def load_model():
    BASE_MODEL = "microsoft/Phi-3-mini-4k-instruct"
    ADAPTER = "./results/final_dual_task_model_adapter"
    return FeedbackAnalyzer(base_model_name=BASE_MODEL, adapter_path=ADAPTER)

with st.spinner('Loading AI Model for the session... This may take a moment.'):
    analyzer = load_model()

# --- Session State Initialization ---
if 'results' not in st.session_state:
    st.session_state.results = []
if 'last_uploaded_file' not in st.session_state:
    st.session_state.last_uploaded_file = None

# --- UI Design ---
with st.sidebar:
    st.title("🤖 AI Feedback Analyzer")
    st.markdown("---")
    app_mode = st.radio("Choose your persona:", ("Developer", "Product Manager", "QA / Support"))
    st.markdown("---")

    # Mode 1: Live Triage
    st.header("Live Triage")
    live_text = st.text_area("Paste a single comment here:", height=150, key="live_text_input")
    if st.button("Analyze Comment"):
        if live_text:
            with st.spinner('Analyzing...'):
                result = analyzer.analyze(live_text)
                result['original_text'] = live_text
                st.session_state.results.insert(0, result)
        else:
            st.warning("Please paste a comment to analyze.")

    st.markdown("---")

    # Mode 2: Batch Analysis with Mini-Batching
    st.header("Batch Analysis")
    uploaded_file = st.file_uploader("Upload a CSV with a 'text' column", type=["csv"])
    
    # Define a manageable batch size
    MINI_BATCH_SIZE = 4 # You can adjust this. 4 or 8 is a good starting point for a 6GB card.

    if uploaded_file is not None:
        if uploaded_file.name != st.session_state.last_uploaded_file:
            st.session_state.last_uploaded_file = uploaded_file.name # Mark as being processed
            
            df = pd.read_csv(uploaded_file)
            if 'text' in df.columns:
                texts_to_analyze = df['text'].dropna().tolist()
                total_comments = len(texts_to_analyze)
                st.info(f"Starting analysis of {total_comments} comments...")

                all_batch_results = []
                # Create a placeholder for the progress bar and status text
                progress_text = "Analysis in progress. Please wait."
                progress_bar = st.progress(0, text=progress_text)

                # Process the data in mini-batches
                for i in range(0, total_comments, MINI_BATCH_SIZE):
                    # Get the current mini-batch
                    batch_texts = texts_to_analyze[i:i + MINI_BATCH_SIZE]
                    
                    # Analyze the mini-batch
                    batch_results = analyzer.analyze_batch(batch_texts)
                    
                    # Combine results with original text
                    for j, result in enumerate(batch_results):
                        result['original_text'] = batch_texts[j]
                    
                    all_batch_results.extend(batch_results)

                    # Update the progress bar and text
                    progress_percentage = min((i + MINI_BATCH_SIZE) / total_comments, 1.0)
                    progress_bar.progress(progress_percentage, text=f"Analyzed {min(i + MINI_BATCH_SIZE, total_comments)} / {total_comments} comments...")

                # Prepend new results to the master list
                st.session_state.results = all_batch_results + st.session_state.results
                st.success("Batch analysis complete!")
                st.rerun() # Rerun to update the view
            else:
                st.error("CSV file must contain a 'text' column.")
    
    st.markdown("---")
    if st.button("Clear All Results"):
        st.session_state.results = []
        st.session_state.last_uploaded_file = None
        st.rerun()

# --- Main Content Area ---
st.title(f"Dashboard - {app_mode} View")

# In your dashboard.py file

def get_filtered_results(persona):
    """
    Filters the master list of results based on the selected persona.
    This function is now corrected for the QA/Support view.
    """
    if not st.session_state.results: 
        return []
    
    if persona == "Developer":
        # Developers focus only on actionable bugs.
        return [r for r in st.session_state.results if r['category'] == 'Bug Report']
    
    elif persona == "Product Manager":
        # PMs want the full picture of user sentiment and ideas.
        return [r for r in st.session_state.results if r['category'] in ['Feature Request', 'Complaint', 'Positive Feedback']]
    
    elif persona == "QA / Support":
        # QA/Support needs to see all potential user problems. THIS IS THE FIXED LINE.
        return [r for r in st.session_state.results if r['category'] in ['Bug Report', 'Complaint', 'Question']]
    
    # As a fallback, if no persona matches, return everything.
    return st.session_state.results

filtered_results = get_filtered_results(app_mode)

# KPI Section
# --- NEW, DYNAMIC KPI Section ---
st.markdown("### Key Metrics")

# Calculate all counts once
total_analyzed = len(st.session_state.results)
bug_reports_count = len([r for r in st.session_state.results if r['category'] == 'Bug Report'])
complaints_count = len([r for r in st.session_state.results if r['category'] == 'Complaint'])
feature_requests_count = len([r for r in st.session_state.results if r['category'] == 'Feature Request'])
positive_feedback_count = len([r for r in st.session_state.results if r['category'] == 'Positive Feedback'])
questions_count = len([r for r in st.session_state.results if r['category'] == 'Question'])

# Display metrics based on the selected persona
if app_mode == "Developer":
    cols = st.columns(3)
    cols[0].metric("Total Analyzed", total_analyzed)
    cols[1].metric("🔴 Bug Reports", bug_reports_count)
    cols[2].metric("🟢 Questions", questions_count)

elif app_mode == "Product Manager":
    cols = st.columns(4)
    cols[0].metric("Total Analyzed", total_analyzed)
    cols[1].metric("🟠 Complaints", complaints_count)
    cols[2].metric("🔵 Feature Requests", feature_requests_count)
    cols[3].metric("🟣 Positive Feedback", positive_feedback_count)

elif app_mode == "QA / Support":
    cols = st.columns(4)
    cols[0].metric("Total Analyzed", total_analyzed)
    cols[1].metric("🔴 Bug Reports", bug_reports_count)
    cols[2].metric("🟠 Complaints", complaints_count)
    cols[3].metric("🟢 Questions", questions_count)

st.markdown("---")

# Display Results
if not filtered_results:
    st.info("No feedback to display. Analyze a comment or upload a file to get started.")
else:
    st.markdown(f"### Displaying {len(filtered_results)} relevant results for {app_mode}")
    category_colors = {
        "Bug Report": "red", "Complaint": "orange", "Feature Request": "blue",
        "Question": "green", "Positive Feedback": "violet", "Parsing Error": "grey"
    }
    for result in filtered_results:
        category = result.get('category', 'N/A')
        summary = result.get('summary', 'N/A')
        original_text = result.get('original_text', 'N/A')
        color = category_colors.get(category, "grey")

        with st.container(border=True):
            st.markdown(f"**Category:** :{color}[{category}]")
            st.write(f"**Summary:** {summary}")
            with st.expander("View Original Comment"):
                st.text(original_text)