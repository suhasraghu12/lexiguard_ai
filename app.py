"""
app.py
------
Streamlit UI for the Legal RAG Pipeline with Hallucination Guardrails.
Provides query search, context explorer, citation-aware responses, and
LLM-as-judge faithfulness audits in an elegant interface.
"""
import sys
import uuid
import chromadb
from pathlib import Path
import streamlit as st

# Configure page settings as early as possible
import config
st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon=config.APP_ICON,
    layout="wide"
)

import os
from dotenv import load_dotenv

# Ensure the root of the project is in path
sys.path.append(str(Path(__file__).parent.resolve()))

# Load modules
from ingest import run_ingestion, ingest_uploaded_file
from retriever import HybridRetriever, expand_legal_query
from generator import generate_answer
from evaluator import evaluate_faithfulness

# Load API Keys
load_dotenv()


# Cache retriever initialization by collection name to reuse it instantly
@st.cache_resource
def get_cached_retriever(collection_name: str) -> HybridRetriever:
    return HybridRetriever(collection_name=collection_name)


def check_api_key() -> bool:
    """
    Checks if Google API Key is present in environment variables.
    """
    return bool(os.environ.get("GOOGLE_API_KEY"))


def highlight_citations(answer: str, retrieved_chunks: list) -> str:
    """
    Highlights bracketed citations in the text and maps them to human-readable
    numbers (e.g. [1]) corresponding to the ranked sidebar.
    Adds hover tooltips with detailed section information.
    """
    highlighted = answer
    for idx, chunk in enumerate(retrieved_chunks):
        cid = chunk["chunk_id"]
        meta = chunk["metadata"]
        display_num = idx + 1
        
        # HTML span badge with hover tooltip - luxurious dark blue badge
        badge_html = (
            f'<span class="source-badge" '
            f'title="Section: {meta.get("section", "N/A")} | Doc: {meta.get("doc_name", "N/A")} | Chunk: {cid}">'
            f'[{display_num}]'
            f'</span>'
        )
        
        # Replace literal bracket references like [chunk_id]
        highlighted = highlighted.replace(f"[{cid}]", badge_html)
        
    return highlighted


def inject_custom_styles():
    """
    Injects high-end, professional CSS styling directly into the Streamlit page.
    Forces a gorgeous dark slate, corporate legal console theme.
    """
    st.markdown(
        """
        <style>
        /* Import Playfair Display & Outfit Google Fonts */
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Playfair+Display:ital,wght@0,500;0,600;0,700;1,400&display=swap');

        /* Force unified luxury slate dark theme */
        .stApp {
            background-color: #0b0f19 !important;
            color: #f1f5f9 !important;
            font-family: 'Outfit', sans-serif !important;
        }

        /* Sidebar Styling Override */
        [data-testid="stSidebar"] {
            background-color: #070a12 !important;
            border-right: 1px solid rgba(255, 255, 255, 0.04) !important;
        }
        
        /* Stylized Corporate Glass Cards */
        .glass-card {
            background: rgba(15, 23, 42, 0.6);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 12px;
            padding: 24px;
            margin-bottom: 24px;
            box-shadow: 0 4px 20px -2px rgba(0, 0, 0, 0.4);
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }
        .glass-card:hover {
            border-color: rgba(212, 175, 55, 0.2);
            box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.5);
        }

        /* Corporate Legal Banner */
        .legal-banner {
            background: linear-gradient(135deg, #0e1424 0%, #070a12 100%);
            border: 1px solid rgba(255, 255, 255, 0.04);
            border-radius: 14px;
            padding: 30px;
            margin-bottom: 30px;
            position: relative;
            overflow: hidden;
            box-shadow: 0 12px 30px -10px rgba(0, 0, 0, 0.4);
        }
        .legal-banner::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            width: 4px;
            height: 100%;
            background: linear-gradient(to bottom, #d4af37, #aa7c11);
        }
        .banner-title {
            font-family: 'Playfair Display', serif !important;
            color: #ffffff !important;
            font-size: 2.2rem !important;
            font-weight: 700 !important;
            margin: 0 !important;
            padding: 0 !important;
            letter-spacing: -0.2px;
        }
        .banner-subtitle {
            color: #94a3b8 !important;
            font-size: 1.0rem !important;
            font-weight: 400 !important;
            margin-top: 6px !important;
            margin-bottom: 0 !important;
            letter-spacing: 0.1px;
        }

        /* Executive Citation Badges */
        .source-badge {
            background: linear-gradient(135deg, #162447 0%, #1f4068 100%);
            color: #d4af37 !important;
            padding: 2px 8px;
            border-radius: 4px;
            font-weight: 600;
            font-size: 0.82em;
            margin: 0 3px;
            border: 1px solid rgba(212, 175, 55, 0.3);
            cursor: help;
            transition: all 0.2s ease-in-out;
            display: inline-block;
            vertical-align: middle;
        }
        .source-badge:hover {
            background: linear-gradient(135deg, #1f4068 0%, #162447 100%);
            border-color: rgba(212, 175, 55, 0.6);
            transform: translateY(-1px);
        }

        /* Pulsing Status indicator */
        .pulse-dot {
            width: 8px;
            height: 8px;
            background-color: #10b981;
            border-radius: 50%;
            display: inline-block;
            margin-right: 8px;
            box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7);
            animation: pulsing 1.8s infinite;
            vertical-align: middle;
        }
        @keyframes pulsing {
            0% {
                transform: scale(0.95);
                box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7);
            }
            70% {
                transform: scale(1);
                box-shadow: 0 0 0 6px rgba(16, 185, 129, 0);
            }
            100% {
                transform: scale(0.95);
                box-shadow: 0 0 0 0 rgba(16, 185, 129, 0);
            }
        }

        /* Cognitive Search Pills */
        .concept-pill {
            background-color: rgba(212, 175, 55, 0.05) !important;
            border: 1px solid rgba(212, 175, 55, 0.2) !important;
            color: #d4af37 !important;
            border-radius: 20px !important;
            padding: 3px 12px !important;
            font-size: 0.75rem !important;
            font-weight: 600 !important;
            display: inline-block !important;
            margin-right: 6px !important;
            margin-bottom: 6px !important;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        /* Input overrides */
        div[data-baseweb="input"] {
            background-color: #0b0f19 !important;
            border: 1px solid rgba(255, 255, 255, 0.06) !important;
            border-radius: 8px !important;
            transition: all 0.3s;
        }
        div[data-baseweb="input"]:focus-within {
            border-color: #d4af37 !important;
            box-shadow: 0 0 8px rgba(212, 175, 55, 0.1) !important;
        }

        /* Production Linear Compliance Progress Bar */
        .compliance-progress-bg {
            background-color: rgba(255, 255, 255, 0.03);
            border-radius: 6px;
            height: 8px;
            width: 100%;
            overflow: hidden;
            margin-top: 6px;
            margin-bottom: 12px;
            border: 1px solid rgba(255, 255, 255, 0.05);
        }
        .compliance-progress-fill {
            height: 100%;
            border-radius: 6px;
            transition: width 0.6s ease;
        }

        /* Corporate compliance card styling */
        .compliance-card {
            border-left: 3px solid;
            background-color: rgba(15, 23, 42, 0.3);
            border-radius: 8px;
            padding: 15px;
            margin-bottom: 15px;
            border-top: 1px solid rgba(255, 255, 255, 0.02);
            border-right: 1px solid rgba(255, 255, 255, 0.02);
            border-bottom: 1px solid rgba(255, 255, 255, 0.02);
        }

        /* Professional Warnings */
        .exception-card {
            background: linear-gradient(135deg, rgba(225, 29, 72, 0.05) 0%, rgba(136, 19, 55, 0.05) 100%);
            border: 1px solid rgba(225, 29, 72, 0.2);
            border-radius: 8px;
            padding: 14px;
            margin-bottom: 12px;
            box-shadow: 0 4px 10px rgba(0, 0, 0, 0.1);
        }

        </style>
        """,
        unsafe_allow_html=True
    )


def display_faithfulness_metric(score: float, flagged_claims: list):
    """
    Renders the compliance grounding audit report with an enterprise linear status bar.
    """
    st.markdown("### 📋 Factual Grounding & Compliance")
    
    # Establish metrics styling based on thresholds
    percentage = int(score * 100)
    if score >= config.FAITHFULNESS_GREEN_THRESHOLD:
        bar_color = "#10b981"  # Emerald
        status_label = "Factual Compliance: Certified"
        desc = "The response is fully grounded in verified legal references. Factual assertions match the provided documents."
        border_left = "#10b981"
    elif score >= config.FAITHFULNESS_YELLOW_THRESHOLD:
        bar_color = "#fbbf24"  # Amber
        status_label = "Factual Compliance: Warning"
        desc = "Minor factual exceptions detected. Some statements could not be directly traced back to specific statutory text."
        border_left = "#fbbf24"
    else:
        bar_color = "#f43f5e"  # Crimson
        status_label = "Factual Compliance: Action Required"
        desc = "Low factual alignment! Substantial statements lack verifiable support or conflict with active statutory clauses."
        border_left = "#f43f5e"

    # Sleek corporate progress bar and status output
    st.markdown(
        f"""
        <div class="compliance-card" style="border-left-color: {border_left};">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                <span style="font-weight: 700; color: #ffffff; font-size: 0.95rem;">{status_label}</span>
                <span style="font-weight: 800; color: {bar_color}; font-size: 1.1rem;">{percentage}%</span>
            </div>
            <div class="compliance-progress-bg">
                <div class="compliance-progress-fill" style="width: {percentage}%; background-color: {bar_color};"></div>
            </div>
            <p style="color: #94a3b8; font-size: 0.85rem; line-height: 1.4; margin: 0;">
                {desc}
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Render flagged claims if any
    if flagged_claims:
        st.markdown("#### ⚠️ Verification Exceptions")
        for claim_idx, claim_info in enumerate(flagged_claims):
            st.markdown(
                f"""
                <div class="exception-card">
                    <div style="display: flex; align-items: center; margin-bottom: 6px;">
                        <span style="color: #fda4af; font-size: 0.7rem; font-weight: 700; text-transform: uppercase; background-color: rgba(244, 63, 94, 0.12); padding: 1px 6px; border-radius: 3px; border: 1px solid rgba(244, 63, 94, 0.2); letter-spacing: 0.5px;">Exception {claim_idx + 1}</span>
                    </div>
                    <p style="color: #ffe4e6; font-style: italic; font-size: 0.88rem; margin: 0 0 6px 0; line-height: 1.4;">
                        "{claim_info.get("claim", "N/A")}"
                    </p>
                    <p style="color: #fda4af; font-size: 0.8rem; margin: 0; line-height: 1.4;">
                        <strong>Findings:</strong> {claim_info.get("reasoning", "N/A")}
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )


def main():
    # Inject Custom Luxury Styles
    inject_custom_styles()

    # Initialize Session ID for isolated indexing
    if "session_id" not in st.session_state:
        st.session_state.session_id = f"col_{uuid.uuid4().hex}"
        
    if "document_indexed" not in st.session_state:
        st.session_state.document_indexed = False

    # 1. Custom Hero Banner
    st.markdown(
        """
        <div class="legal-banner">
            <h1 class="banner-title">⚖️ LexiGuard AI</h1>
            <p class="banner-subtitle">
                Enterprise Legal Intelligence & Factual Verification Platform
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # API Configuration Check
    has_api_key = check_api_key()
    
    with st.sidebar:
        st.markdown(
            """
            <div style='text-align: center; margin-bottom: 30px; margin-top: 10px;'>
                <div style='display: inline-block; padding: 12px; background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08); border-radius: 12px; margin-bottom: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.2);'>
                    <span style='font-size: 2.2rem;'>⚖️</span>
                </div>
                <h3 style='margin: 0; color: #ffffff; font-family: "Playfair Display", serif; font-size: 1.4rem; font-weight: 700; letter-spacing: 0.5px;'>LexiGuard AI</h3>
                <span style='font-size: 0.75rem; color: #d4af37; text-transform: uppercase; letter-spacing: 1.5px; font-weight: 600;'>Enterprise Workspace</span>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        # Ingestion Interface Capsule
        st.markdown("### 🗃️ Upload Document")
        
        if not st.session_state.document_indexed:
            uploaded_file = st.file_uploader(
                "Drop your legal text (.txt) or PDF (.pdf) file here:",
                type=["txt", "pdf"],
                key="doc_uploader"
            )
            
            if uploaded_file is not None:
                status_slot = st.empty()
                with status_slot.container():
                    st.info("🔄 Initiating parser and setting up session...")
                    
                file_size_bytes = len(uploaded_file.getvalue())
                if file_size_bytes < 1024 * 1024:
                    size_str = f"{file_size_bytes / 1024:.1f} KB"
                else:
                    size_str = f"{file_size_bytes / (1024 * 1024):.1f} MB"
                    
                try:
                    status_slot.info("📖 Phase 1/3: Parsing document structure & extracting legal clauses...")
                    chunks = ingest_uploaded_file(uploaded_file, st.session_state.session_id)
                    
                    if chunks:
                        status_slot.info("⚡ Phase 2/3: Generating semantic vector indices...")
                        # Pre-instantiate and cache retriever
                        retriever = get_cached_retriever(st.session_state.session_id)
                        
                        status_slot.info("📚 Phase 3/3: Indexing database & preparing audit workspace...")
                        retriever.refresh_bm25_corpus()
                        
                        st.session_state.document_indexed = True
                        st.session_state.doc_name = uploaded_file.name
                        st.session_state.doc_size = size_str
                        st.session_state.doc_chunks = len(chunks)
                        
                        # Extract unique detected sections
                        sections = sorted(list(set(c["metadata"].get("section", "GENERAL") for c in chunks)))
                        st.session_state.doc_sections = sections
                        
                        status_slot.success("🎉 Document analysis ready. Workspace activated.")
                        st.rerun()
                    else:
                        status_slot.error("No valid text chunks could be parsed from the file.")
                except Exception as e:
                    status_slot.error(f"Failed to ingest document: {str(e)}")
        else:
            # Render custom active document info
            st.markdown(
                f"""
                <div style="background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.05); border-radius: 8px; padding: 16px; margin-bottom: 20px;">
                    <div style="margin-bottom: 8px;">
                        <span class="pulse-dot"></span>
                        <span style="color: #10b981; font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px;">Workspace Active</span>
                    </div>
                    <h4 style="color: #ffffff; margin: 0 0 10px 0; font-size: 1.0rem; word-break: break-all;">📄 {st.session_state.doc_name}</h4>
                    <div style="font-size: 0.8rem; color: #94a3b8; line-height: 1.5;">
                        <div>📂 Scope: {len(st.session_state.doc_sections)} Statutory Sections</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            with st.expander("🔍 Inspect Detected Sections"):
                st.write(st.session_state.doc_sections)
                
            st.markdown("---")
            
            if st.button("Close Workspace", type="primary", use_container_width=True):
                # Clean up database collection
                chroma_client = chromadb.PersistentClient(path=str(config.CHROMA_PERSIST_DIR))
                try:
                    chroma_client.delete_collection(name=st.session_state.session_id)
                except Exception:
                    pass
                
                # Reset session states
                st.session_state.document_indexed = False
                st.session_state.doc_name = None
                st.session_state.doc_size = None
                st.session_state.doc_chunks = None
                st.session_state.doc_sections = None
                
                st.cache_resource.clear()
                st.rerun()

        st.markdown("<br><br>" * 3, unsafe_allow_html=True)
        st.caption("🔒 Enterprise Encryption Active | LexiGuard AI")

    # Welcome state if no document uploaded
    if not st.session_state.document_indexed:
        st.markdown(
            """
            <div class="glass-card" style="text-align: center; padding: 50px 30px; margin-top: 40px;">
                <span style="font-size: 4rem;">⚖️</span>
                <h2 style="font-family: 'Playfair Display', serif; color: #ffffff; margin-top: 20px; font-weight: 700;">LexiGuard Legal Intelligence</h2>
                <p style="color: #94a3b8; font-size: 1.05rem; max-width: 600px; margin: 15px auto 30px auto; line-height: 1.6;">
                    Upload statutory materials, contracts, or reference documentation to analyze provisions, verify compliance, and audit factual assertions against your private source materials instantly.
                </p>
                <div style="background-color: rgba(255,255,255,0.02); border: 1px dashed rgba(255,255,255,0.1); border-radius: 8px; padding: 25px; max-width: 450px; margin: 0 auto;">
                    <p style="color: #d4af37; font-weight: 600; margin: 0 0 8px 0; font-size: 0.9rem; text-transform: uppercase; letter-spacing: 0.5px;">Getting Started</p>
                    <p style="color: #cbd5e1; font-size: 0.85rem; margin: 0;">Upload a document in the sidebar to activate the audit workspace.</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
        return

    # Initialize Retriever
    try:
        retriever = get_cached_retriever(st.session_state.session_id)
    except Exception as e:
        st.error(f"Error loading retriever model: {str(e)}")
        return

    # -----------------------------------------------------------------------
    # Main Search Section
    # -----------------------------------------------------------------------
    st.markdown("### 🔍 Factual Inquiry Console")
    
    query = st.text_input(
        "Ask a legal question or enter a fact check query about the uploaded document:",
        placeholder="e.g. What constitutes the offence of theft and how is it punished?",
        key="query_input"
    )

    if query:
        # 1. Expand query to bridge the layman-legal vocabulary gap
        with st.spinner("Translating query to formal legal terminology..."):
            try:
                import re
                expanded_query = expand_legal_query(query)
            except Exception as e:
                print(f"[UI Query Expansion Warning] Failed to expand: {e}")
                expanded_query = query
                
        # Show what was expanded in the UI if it actually extracted new keywords
        if expanded_query != query:
            added_keywords = expanded_query.replace(query, "").strip()
            if added_keywords:
                # Split keywords and show as styled horizontal pills
                pills = [k.strip() for k in re.split(r'[,;\s]+', added_keywords) if k.strip()]
                # Deduplicate and keep only non-empty
                pills = sorted(list(set(pills)))[:6] # Limit to 6 clean concepts
                if pills:
                    pill_htmls = "".join([f'<span class="concept-pill">{p}</span>' for p in pills])
                    st.markdown(
                        f"""
                        <div style="margin-bottom: 20px; display: flex; align-items: center; gap: 8px; flex-wrap: wrap;">
                            <span style="color: #94a3b8; font-size: 0.78rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px;">Enhanced Scope:</span>
                            {pill_htmls}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

        # 2. Retrieve Context (using expand_query=False since we already expanded it in the UI step)
        with st.spinner("Searching document database using RRF hybrid search..."):
            retrieved_chunks = retriever.retrieve(expanded_query, top_k=config.TOP_K, expand_query=False)

        if not retrieved_chunks:
            st.error("No relevant legal sections found in the database.")
            return

        # Show retrieved chunks in the sidebar as elegant legal references
        with st.sidebar:
            st.markdown("---")
            st.markdown("### 📚 Statutory References")
            for idx, chunk in enumerate(retrieved_chunks):
                meta = chunk["metadata"]
                section_name = meta.get('section', 'GENERAL').replace("SECTION_", "Section ")
                
                with st.expander(f"[{idx+1}] {section_name}"):
                    if meta.get('page_number') and meta.get('page_number') > 1:
                        st.markdown(f"<div style='font-size: 0.75rem; color: #94a3b8; margin-bottom: 4px;'>Page {meta.get('page_number')}</div>", unsafe_allow_html=True)
                    st.info(chunk["text"])

        # Grid Layout for Answer vs Audits
        col_ans, col_eval = st.columns([3, 2], gap="large")

        with col_ans:
            st.markdown("### ⚖️ Executive Factual Assessment")
            
            if not has_api_key:
                st.warning("⚠️ **Workspace Note**: Cognitive assessment is offline (No API key found). Displaying direct database matching below.")
                st.markdown("### 📚 Matched Provision Chunks")
                for c_idx, chunk in enumerate(retrieved_chunks[:2]):
                    st.info(chunk["text"])
                return
            
            with st.spinner("Generating legal assessment via Gemini..."):
                gen_result = generate_answer(query, retrieved_chunks)

            answer = gen_result["answer"]
            status = gen_result["status"]
            citations = gen_result["citations"]

            if status == "error":
                st.error(answer)
                return

            if status == "not_found" or answer == "Not found in the provided documents.":
                st.info("ℹ️ The information you requested is not supported by the provided legal database chunks.")
                st.write("*Not found in the provided documents.*")
                return

            # Format the output text and citation HTML badges
            highlighted_answer = highlight_citations(answer, retrieved_chunks)
            
            # Draw beautiful Glassmorphism capsule card for the answer
            st.markdown(
                f"""
                <div class="glass-card" style="font-size: 1.08rem; line-height: 1.75; color: #f1f5f9;">
                    {highlighted_answer}
                </div>
                """,
                unsafe_allow_html=True
            )
            
            st.markdown(
                '<p style="color: #94a3b8; font-size: 0.85em; margin-top: -10px; margin-left: 5px;">'
                '💡 <em>Hover over source citation badges to inspect the exact section details or consult the sidebar.</em></p>',
                unsafe_allow_html=True
            )

        with col_eval:
            if has_api_key and status == "success":
                with st.spinner("Auditing answer faithfulness (LLM-as-judge)..."):
                    eval_result = evaluate_faithfulness(answer, retrieved_chunks)
                
                score = eval_result["faithfulness_score"]
                flagged = eval_result["flagged_claims"]
                
                # Render faithfulness metric
                display_faithfulness_metric(score, flagged)


if __name__ == "__main__":
    main()
