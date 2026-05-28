import streamlit as st
import os
from rag_engine import RAGEngine
from copilot import SmartSupportCopilot

# Page config
st.set_page_config(
    page_title="Smart Support Copilot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium CSS
st.markdown("""
<style>
    /* Dark glassmorphic background & main styling */
    .stApp {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        color: #F8FAFC;
    }
    
    /* Custom headers styling */
    h1, h2, h3 {
        font-family: 'Outfit', 'Inter', sans-serif !important;
        background: linear-gradient(90deg, #38BDF8 0%, #818CF8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700 !important;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #0B0F19 !important;
        border-right: 1px solid #1E293B;
    }
    
    /* Cards and container elements */
    div.stAlert {
        border-radius: 12px;
        background-color: rgba(30, 41, 59, 0.7);
        border: 1px solid #334155;
    }
    
    /* Badge element styling */
    .badge-trouble {
        background-color: #EF4444;
        color: white;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    .badge-compare {
        background-color: #F59E0B;
        color: white;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    .badge-general {
        background-color: #10B981;
        color: white;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    
    /* Source block box styling */
    .source-box {
        border-left: 4px solid #38BDF8;
        background-color: rgba(56, 189, 248, 0.05);
        padding: 10px;
        border-radius: 0 8px 8px 0;
        margin-bottom: 8px;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)

# App Title & Description
st.title("🤖 Smart Support Copilot")
st.markdown("##### *Your Intelligent RAG-Driven Samsung Support Assistant*")
st.write("---")

# Session state initialization
if "rag_engine" not in st.session_state:
    with st.spinner("Initializing RAG Engine & Loading default manual (galaxy.txt)..."):
        rag = RAGEngine()
        # Initialize default galaxy.txt if present
        default_file = "galaxy.txt"
        if os.path.exists(default_file):
            rag.initialize_with_default_docs(default_file)
        st.session_state.rag_engine = rag

if "copilot" not in st.session_state:
    st.session_state.copilot = SmartSupportCopilot(rag_engine=st.session_state.rag_engine)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Sidebar Controls
with st.sidebar:
    st.image("https://img.icons8.com/clouds/200/000000/bot.png", width=150)
    st.markdown("### 📂 Knowledge Repository")
    
    # Preloaded manual status
    st.info("✅ Pre-loaded manual: **galaxy.txt** is active.")
    
    st.markdown("---")
    st.markdown("### 📤 Upload Product Manuals / FAQs")
    uploaded_files = st.file_uploader(
        "Upload additional PDF or TXT documents to extend the knowledge base:",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )
    
    if uploaded_files:
        for uploaded_file in uploaded_files:
            file_name = uploaded_file.name
            # Check if already processed to avoid duplicating embeds
            if "processed_files" not in st.session_state:
                st.session_state.processed_files = set()
                
            if file_name not in st.session_state.processed_files:
                with st.spinner(f"Processing and indexing {file_name}..."):
                    try:
                        if file_name.endswith(".txt"):
                            text_content = uploaded_file.read().decode("utf-8")
                        else: # PDF
                            text_content = st.session_state.rag_engine.extract_text_from_pdf(uploaded_file)
                            
                        st.session_state.rag_engine.add_document(text_content, file_name)
                        st.session_state.processed_files.add(file_name)
                        st.success(f"Successfully indexed: {file_name}!")
                    except Exception as e:
                        st.error(f"Failed to process {file_name}: {str(e)}")
                        
    st.markdown("---")
    st.markdown("### ⚙️ Session Settings")
    if st.button("🔄 Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

# Display Chat History
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Show insights if stored in message metadata
        if "metadata" in message and message["metadata"]:
            meta = message["metadata"]
            badge_html = ""
            if meta["query_type"] == "Troubleshooting":
                badge_html = '<span class="badge-trouble">🔧 Troubleshooting</span>'
            elif meta["query_type"] == "Product Comparison":
                badge_html = '<span class="badge-compare">⚖️ Product Comparison</span>'
            else:
                badge_html = '<span class="badge-general">📖 General Knowledge</span>'
                
            with st.expander("🔍 System Insights & Sources"):
                st.markdown(f"**Query Type:** {badge_html}", unsafe_allow_html=True)
                st.markdown(f"**Self-Contained Query:** `{meta['resolved_query']}`")
                st.markdown("**Retrieved Knowledge Sources:**")
                for s in meta["sources"]:
                    score_info = f"(Relevance Score: {s['score']:.4f})" if s['score'] is not None else ""
                    st.markdown(
                        f"<div class='source-box'>"
                        f"<b>Source:</b> {s['source']} (Chunk {s['chunk_index']}) {score_info}<br/>"
                        f"<i>{s['content']}</i>"
                        f"</div>",
                        unsafe_allow_html=True
                    )

# Input for new query
if user_query := st.chat_input("Ask a question (e.g. 'Why is my Galaxy S24 overheating?', 'Compare S23 vs S24', or 'How to reset TV?')"):
    # Display User message
    with st.chat_message("user"):
        st.markdown(user_query)
        
    # Append to chat history
    st.session_state.chat_history.append({"role": "user", "content": user_query})
    
    # Process using Copilot
    with st.chat_message("assistant"):
        with st.spinner("Analyzing query, retrieving documents and preparing response..."):
            result = st.session_state.copilot.generate_response(
                user_query, 
                chat_history=st.session_state.chat_history[:-1] # Exclude current query from history to avoid duplication
            )
            
            response_text = result["response"]
            query_type = result["query_type"]
            resolved_query = result["resolved_query"]
            sources = result["sources"]
            
            st.markdown(response_text)
            
            # Display Insights
            badge_html = ""
            if query_type == "Troubleshooting":
                badge_html = '<span class="badge-trouble">🔧 Troubleshooting</span>'
            elif query_type == "Product Comparison":
                badge_html = '<span class="badge-compare">⚖️ Product Comparison</span>'
            else:
                badge_html = '<span class="badge-general">📖 General Knowledge</span>'
                
            with st.expander("🔍 System Insights & Sources"):
                st.markdown(f"**Query Type:** {badge_html}", unsafe_allow_html=True)
                st.markdown(f"**Self-Contained Query:** `{resolved_query}`")
                st.markdown("**Retrieved Knowledge Sources:**")
                for s in sources:
                    score_info = f"(Relevance Score: {s['score']:.4f})" if s['score'] is not None else ""
                    st.markdown(
                        f"<div class='source-box'>"
                        f"<b>Source:</b> {s['source']} (Chunk {s['chunk_index']}) {score_info}<br/>"
                        f"<i>{s['content']}</i>"
                        f"</div>",
                        unsafe_allow_html=True
                    )
                    
            # Save message with metadata to session history
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": response_text,
                "metadata": {
                    "query_type": query_type,
                    "resolved_query": resolved_query,
                    "sources": sources
                }
            })
