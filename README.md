# ⚖️ LexiGuard AI — Enterprise Legal Intelligence & Audit Platform

LexiGuard AI is a production-grade, session-isolated **Retrieval-Augmented Generation (RAG) System** designed to perform precision-guided compliance audits, statutory analysis, and contract fact-checking. 

By fusing high-speed local dense embeddings (BGE) with sparse keyword indexes (BM25), translating colloquial layman terms into statutory nomenclature, and running real-time structured LLM-as-judge faithfulness audits, LexiGuard AI ensures legal query answers are highly accurate and completely free of hallucinations.

---

## 🚀 Key Architectural Features

1. **Ad-Hoc Active Workspace**: Users drag-and-drop plain text (`.txt`) or PDFs (`.pdf`) directly in the UI. The files are parsed on the fly into paragraph boundaries, with structural section and page details automatically mapped to metadata.
2. **Local Embedding Singleton Cache**: Dense embeddings are generated locally using the `BAAI/bge-small-en-v1.5` HuggingFace transformer model. The model is cached in a Python module-level singleton in memory to eliminate ingestion overhead and maximize upload speed.
3. **Session-Isolated ChromaDB Database**: Dynamic browser tab sessions are mapped to unique UUID-based ChromaDB collections. Uploads dynamically register new collections, and teardowns physically destroy indices on workspace closure to avoid memory leaks.
4. **Dense-Sparse Hybrid Retrieval (RRF)**: Merges dense semantic similarities from ChromaDB with sparse term frequencies from a dynamically fitted `BM25Okapi` index. Candidates are combined using Reciprocal Rank Fusion (RRF) with symmetrical dense/sparse weights and a smoothing constant ($k=60$).
5. **Cognitive Concept Mapping (Query Expansion)**: Layman situational language (e.g., *"someone threatening to publish my pictures for money"*) is translated via a fast, low-temperature pre-retrieval LLM call into statutory concepts (e.g., *extortion, Chapter XVII, blackmail, threat*). These terms are fused with the original search query to dramatically increase BM25 and vector search recall.
6. **Executive Citation-Aware Assessment**: Generates legal assessments based *strictly* on retrieved document paragraphs. The generator is instruction-bounded to cite active references in brackets (`[N]`) corresponding to ranked sidebar cards, or gracefully output a refusal message if information is insufficient.
7. **Automated Factual Audit (LLM-as-Judge)**: A structured judge model running in JSON mode splits responses into discrete statements, evaluates whether each statement is supported by the retrieved document chunks, and compiles corporate compliance compliance logs complete with a linear grounding status bar (0% - 100%).

---

## 🛠️ Technology Stack

* **Frontend**: Streamlit styled with a custom dark slate, golden trim, glassmorphic corporate UI.
* **Vector Store**: ChromaDB (Cosine similarity metric).
* **Dense Embedding**: `BAAI/bge-small-en-v1.5` (sentence-transformers running fully locally on CPU/GPU).
* **Sparse Index**: Rank-BM25 (`BM25Okapi`).
* **Document Parsing**: PyPDF & Regex-based paragraph boundary extraction.
* **LLM Engine**: Google Generative AI (Gemini 2.5 Flash as generator and auditor).

---

## 📁 Project Layout

```text
legal_rag/
├── app.py             # LexiGuard AI Enterprise Dashboard (Streamlit UI & custom styles)
├── ingest.py          # Document parsers, local BGE embedding generator, and ChromaDB writer
├── retriever.py       # Hybrid search indexer combining vector search & BM25 fused via RRF
├── generator.py       # Citation-aware legal answer generator strictly bounded by context
├── evaluator.py       # JSON-based LLM-as-judge compliance audit engine
├── config.py          # Centralized global constants, paths, thresholds, and model IDs
├── requirements.txt   # Declared Python packages
├── README.md          # Technical documentation and operations guide
├── .env               # API private key and localized configurations (loaded via dotenv)
└── sample_data/
    └── ipc_sample.txt # Sample statutory Indian Penal Code paragraphs for testing
```

---

## ⚙️ Installation & Setup

### Prerequisite Checklist
* **Python**: 3.9 or higher.
* **API Key**: A valid Google Gemini API key.

### Step 1: Clone and Configure Environment
1. Extract the project codebase files into your working workspace.
2. In the `legal_rag/` directory, verify or create the `.env` file containing your private Google Gemini key:
   ```env
   GOOGLE_API_KEY=your_private_gemini_api_key_here
   ```

### Step 2: Install Dependencies
Install all required libraries using pip:
```bash
pip install -r requirements.txt
```

### Step 3: Run the Platform
Launch the Streamlit web server:
```bash
streamlit run app.py
```
Streamlit will launch, hot-monitoring active file edits, and provide local URL access (usually `http://localhost:8501`).

---

## 🔍 Verification & Operation Guide

### 1. Activating a Workspace
1. Launch the app and observe the empty welcome state branded as **LexiGuard Legal Intelligence**.
2. Locate the **Upload Document** uploader in the sidebar.
3. Drag and drop the text file `sample_data/ipc_sample.txt` or any legal PDF contract.
4. Watch the progress phase indicators in real time:
   - *Phase 1/3: Parsing document structure & extracting legal clauses...*
   - *Phase 2/3: Generating semantic vector indices...*
   - *Phase 3/3: Indexing database & preparing audit workspace...*
5. Once complete, the workspace will transition automatically to reveal the query console, featuring an **Active Workspace Card** and **Statutory References** accordions.

### 2. Executing Grounded Factual Queries
1. Type a layman situational query in the search input, e.g.:
   `"what is the punishment for cheating someone by fake name?"`
2. Observe the **Enhanced Scope** pills under the input. Notice how colloquial terms are mapped to legal categories (e.g. `Deception`, `Fraud`, `Misrepresentation`).
3. Expand individual **Statutory References** in the sidebar to review active document paragraphs retrieved by RRF.
4. Review the **Executive Factual Assessment** card. Notice the clean inline citation badges (`[1]`, `[2]`). Hover over them to inspect page numbers, chapter details, and source names.
5. Review the **Factual Grounding & Compliance** linear report on the right. Verify the grounding percentage matches factual assertions, and examine any listed **Verification Exceptions** for ungrounded claims.

### 3. Closing a Workspace
1. Click the **"Close Workspace"** button in the sidebar.
2. This clears session states, purges memory embeddings cache, and physically destroys the temporary session collection inside ChromaDB to maintain system safety.
