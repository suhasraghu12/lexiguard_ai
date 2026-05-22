"""
ingest.py
---------
Ingestion pipeline for Legal RAG. Loads legal texts (PDF and text files) from
the data directory, chunks them logically by paragraph and section boundaries,
generates dense embeddings using sentence-transformers, and stores them in ChromaDB.
"""

import os
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

import torch
import chromadb
from tqdm import tqdm
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# Import our central configuration
import config


_EMBEDDING_MODEL_CACHE = None

def get_embedding_model() -> SentenceTransformer:
    """
    Initializes and returns the local SentenceTransformer embedding model.
    Uses CUDA if available, otherwise defaults to CPU. Caches the model in memory.
    """
    global _EMBEDDING_MODEL_CACHE
    if _EMBEDDING_MODEL_CACHE is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[Ingest] Loading embedding model '{config.EMBEDDING_MODEL_NAME}' on device: {device}...")
        _EMBEDDING_MODEL_CACHE = SentenceTransformer(config.EMBEDDING_MODEL_NAME, device=device)
    return _EMBEDDING_MODEL_CACHE


def clean_section_name(text: str) -> str:
    """
    Parses a string to detect section numbers (e.g. 'SECTION 300: Murder' -> 'SECTION_300').
    If no section is found, returns 'GENERAL'.
    """
    match = re.search(r'(?:SECTION|Section)\s+(\d+[A-Za-z]*)', text)
    if match:
        return f"SECTION_{match.group(1)}"
    return "GENERAL"


def split_large_text(text: str, max_chars: int = 1200) -> List[str]:
    """
    Splits a block of text that exceeds max_chars into smaller chunks.
    Attempts to split at sentence boundaries (periods, exclamation marks)
    to keep semantic coherence intact.
    """
    if len(text) <= max_chars:
        return [text]

    # Split by sentences using a simple regex pattern that respects abbreviations
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks: List[str] = []
    current_chunk: List[str] = []
    current_len = 0

    for sentence in sentences:
        sentence_len = len(sentence)
        # If a single sentence exceeds the maximum length, force-split it by words
        if sentence_len > max_chars:
            if current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
                current_len = 0
            
            # Splitting long sentence by word groups
            words = sentence.split(" ")
            temp_words: List[str] = []
            temp_len = 0
            for word in words:
                if temp_len + len(word) + 1 > max_chars:
                    chunks.append(" ".join(temp_words))
                    temp_words = [word]
                    temp_len = len(word)
                else:
                    temp_words.append(word)
                    temp_len += len(word) + 1
            if temp_words:
                chunks.append(" ".join(temp_words))
            continue

        if current_len + sentence_len + 1 > max_chars:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentence]
            current_len = sentence_len
        else:
            current_chunk.append(sentence)
            current_len += sentence_len + 1

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


def load_text_file(file_path: Path) -> List[Dict[str, Any]]:
    """
    Loads a plain text legal document and parses it into logical paragraphs.
    Tracks active section headers to attach to chunk metadata.
    """
    print(f"[Ingest] Loading text file: {file_path.name}")
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Split by double newline to identify paragraph boundaries
    raw_blocks = content.split("\n\n")
    processed_chunks: List[Dict[str, Any]] = []
    
    current_section = "GENERAL"
    doc_name = file_path.name

    # We will accumulate short heading blocks to merge them with subsequent paragraphs
    pending_header = ""

    for block in raw_blocks:
        block = block.strip()
        if not block:
            continue

        # Split block into lines to inspect the first line
        lines = block.split("\n")
        first_line = lines[0].strip()

        # Check if the first line is a section or chapter marker
        is_sec_header = bool(re.match(r'^(?:SECTION|Section|CHAPTER|Chapter)\s+\w+', first_line))
        
        if is_sec_header:
            section_id = clean_section_name(first_line)
            if section_id != "GENERAL":
                current_section = section_id
            
            # If the block has only one line, treat it as a standalone header (like a Chapter header)
            if len(lines) == 1:
                pending_header = block
                continue
            else:
                # If the block has multiple lines, the header is on the first line and content follows
                # We want the chunk to contain the header + the content
                text_content = block
        else:
            # Regular block without header
            text_content = block
            if pending_header:
                text_content = f"{pending_header}\n{block}"
                pending_header = ""

        # Validate chunk length constraints
        if len(text_content) < config.MIN_CHUNK_CHARS:
            continue

        # Handle splitting of overly large paragraph blocks
        sub_chunks = split_large_text(text_content, max_chars=config.MAX_CHUNK_CHARS)
        
        for idx, chunk in enumerate(sub_chunks):
            processed_chunks.append({
                "text": chunk,
                "metadata": {
                    "doc_name": doc_name,
                    "section": current_section,
                    "page_number": 1,  # Text files do not have page boundaries
                    "chunk_id": f"{doc_name.split('.')[0]}_{current_section}_{len(processed_chunks)}_{idx}"
                }
            })

    return processed_chunks


def load_pdf_file(file_path: Path) -> List[Dict[str, Any]]:
    """
    Loads a PDF document page-by-page, parsing it into logical paragraphs.
    Maintains page numbers and active section headers in the metadata.
    """
    print(f"[Ingest] Loading PDF file: {file_path.name}")
    reader = PdfReader(file_path)
    processed_chunks: List[Dict[str, Any]] = []
    
    current_section = "GENERAL"
    doc_name = file_path.name
    pending_header = ""

    for page_idx, page in enumerate(reader.pages):
        page_num = page_idx + 1
        page_text = page.extract_text()
        if not page_text:
            continue

        # Split by double newline or single newline if spacing is compact
        raw_blocks = page_text.split("\n\n")
        if len(raw_blocks) <= 1:
            raw_blocks = page_text.split("\n")

        for block in raw_blocks:
            block = block.strip()
            if not block:
                continue

            # Split block into lines to inspect the first line
            lines = block.split("\n")
            first_line = lines[0].strip()

            # Check if the first line is a section or chapter marker
            is_sec_header = bool(re.match(r'^(?:SECTION|Section|CHAPTER|Chapter)\s+\w+', first_line))
            
            if is_sec_header:
                section_id = clean_section_name(first_line)
                if section_id != "GENERAL":
                    current_section = section_id
                
                # If the block has only one line, treat it as a standalone header (like a Chapter header)
                if len(lines) == 1:
                    pending_header = block
                    continue
                else:
                    # If the block has multiple lines, the header is on the first line and content follows
                    text_content = block
            else:
                text_content = block
                if pending_header:
                    text_content = f"{pending_header}\n{block}"
                    pending_header = ""

            if len(text_content) < config.MIN_CHUNK_CHARS:
                continue

            sub_chunks = split_large_text(text_content, max_chars=config.MAX_CHUNK_CHARS)
            for idx, chunk in enumerate(sub_chunks):
                processed_chunks.append({
                    "text": chunk,
                    "metadata": {
                        "doc_name": doc_name,
                        "section": current_section,
                        "page_number": page_num,
                        "chunk_id": f"{doc_name.split('.')[0]}_{current_section}_{len(processed_chunks)}_{idx}"
                    }
                })

    return processed_chunks


def load_uploaded_text(file_name: str, file_content: str) -> List[Dict[str, Any]]:
    """
    Loads a plain text legal document directly from memory and parses it into logical paragraphs.
    Tracks active section headers to attach to chunk metadata.
    """
    print(f"[Ingest] Loading uploaded text file: {file_name}")
    raw_blocks = file_content.split("\n\n")
    processed_chunks: List[Dict[str, Any]] = []
    
    current_section = "GENERAL"
    doc_name = file_name
    pending_header = ""

    for block in raw_blocks:
        block = block.strip()
        if not block:
            continue

        lines = block.split("\n")
        first_line = lines[0].strip()
        is_sec_header = bool(re.match(r'^(?:SECTION|Section|CHAPTER|Chapter)\s+\w+', first_line))
        
        if is_sec_header:
            section_id = clean_section_name(first_line)
            if section_id != "GENERAL":
                current_section = section_id
            
            if len(lines) == 1:
                pending_header = block
                continue
            else:
                text_content = block
        else:
            text_content = block
            if pending_header:
                text_content = f"{pending_header}\n{block}"
                pending_header = ""

        if len(text_content) < config.MIN_CHUNK_CHARS:
            continue

        sub_chunks = split_large_text(text_content, max_chars=config.MAX_CHUNK_CHARS)
        
        for idx, chunk in enumerate(sub_chunks):
            processed_chunks.append({
                "text": chunk,
                "metadata": {
                    "doc_name": doc_name,
                    "section": current_section,
                    "page_number": 1,
                    "chunk_id": f"{doc_name.split('.')[0]}_{current_section}_{len(processed_chunks)}_{idx}"
                }
            })

    return processed_chunks


def load_uploaded_pdf(file_name: str, file_stream) -> List[Dict[str, Any]]:
    """
    Loads a PDF document page-by-page directly from an uploaded stream, parsing it into logical paragraphs.
    Maintains page numbers and active section headers in the metadata.
    """
    print(f"[Ingest] Loading uploaded PDF file: {file_name}")
    reader = PdfReader(file_stream)
    processed_chunks: List[Dict[str, Any]] = []
    
    current_section = "GENERAL"
    doc_name = file_name
    pending_header = ""

    for page_idx, page in enumerate(reader.pages):
        page_num = page_idx + 1
        page_text = page.extract_text()
        if not page_text:
            continue

        raw_blocks = page_text.split("\n\n")
        if len(raw_blocks) <= 1:
            raw_blocks = page_text.split("\n")

        for block in raw_blocks:
            block = block.strip()
            if not block:
                continue

            lines = block.split("\n")
            first_line = lines[0].strip()
            is_sec_header = bool(re.match(r'^(?:SECTION|Section|CHAPTER|Chapter)\s+\w+', first_line))
            
            if is_sec_header:
                section_id = clean_section_name(first_line)
                if section_id != "GENERAL":
                    current_section = section_id
                
                if len(lines) == 1:
                    pending_header = block
                    continue
                else:
                    text_content = block
            else:
                text_content = block
                if pending_header:
                    text_content = f"{pending_header}\n{block}"
                    pending_header = ""

            if len(text_content) < config.MIN_CHUNK_CHARS:
                continue

            sub_chunks = split_large_text(text_content, max_chars=config.MAX_CHUNK_CHARS)
            for idx, chunk in enumerate(sub_chunks):
                processed_chunks.append({
                    "text": chunk,
                    "metadata": {
                        "doc_name": doc_name,
                        "section": current_section,
                        "page_number": page_num,
                        "chunk_id": f"{doc_name.split('.')[0]}_{current_section}_{len(processed_chunks)}_{idx}"
                    }
                })

    return processed_chunks


def ingest_uploaded_file(uploaded_file, collection_name: str) -> List[Dict[str, Any]]:
    """
    Ingests a user-uploaded PDF or TXT file into a session-isolated ChromaDB collection.
    Cleans up the collection first if it already exists.
    """
    file_name = uploaded_file.name
    print(f"[Ingest] Processing ad-hoc uploaded file '{file_name}' into collection '{collection_name}'...")
    
    # 1. Parse text from uploaded file stream
    if file_name.lower().endswith(".txt"):
        text_content = uploaded_file.getvalue().decode("utf-8")
        all_chunks = load_uploaded_text(file_name, text_content)
    elif file_name.lower().endswith(".pdf"):
        all_chunks = load_uploaded_pdf(file_name, uploaded_file)
    else:
        raise ValueError("Unsupported file format. Please upload a .txt or .pdf file.")

    if not all_chunks:
        print("[Ingest] Warning: No valid text chunks extracted from the file.")
        return []

    # 2. Setup persistent ChromaDB collection
    config.CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=str(config.CHROMA_PERSIST_DIR))
    
    # Clean up collection if it already exists (reset session index)
    try:
        chroma_client.delete_collection(name=collection_name)
        print(f"[Ingest] Cleaned up existing session collection '{collection_name}'.")
    except Exception:
        # Collection didn't exist yet
        pass

    collection = chroma_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    # 3. Generate dense embeddings and upload to Chroma
    embedding_model = get_embedding_model()
    
    documents = [c["text"] for c in all_chunks]
    metadatas = [c["metadata"] for c in all_chunks]
    ids = [c["metadata"]["chunk_id"] for c in all_chunks]

    print(f"[Ingest] Generating local BGE embeddings for {len(documents)} chunks...")
    embeddings = embedding_model.encode(
        documents,
        show_progress_bar=False,
        batch_size=32,
        normalize_embeddings=True
    )

    print(f"[Ingest] Upserting chunks to ChromaDB collection '{collection_name}'...")
    embeddings_list = [emb.tolist() for emb in embeddings]
    
    collection.upsert(
        ids=ids,
        embeddings=embeddings_list,
        documents=documents,
        metadatas=metadatas
    )

    print(f"[Ingest] Success! Registered {collection.count()} chunks in collection '{collection_name}'.")
    return all_chunks


def run_ingestion() -> None:
    """
    Scans the data directory, processes PDF/TXT documents, computes dense embeddings,
    and populates the ChromaDB persistent index.
    """
    # Ensure directories exist
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Gather files to index
    valid_extensions = {".txt", ".pdf"}
    files_to_index = [
        p for p in config.DATA_DIR.iterdir() 
        if p.is_file() and p.suffix.lower() in valid_extensions
    ]

    if not files_to_index:
        print(f"[Ingest] No .txt or .pdf files found in {config.DATA_DIR}.")
        print("[Ingest] Please add files to directory and run ingestion again.")
        return

    print(f"[Ingest] Found {len(files_to_index)} file(s) to index.")

    # 2. Extract paragraphs/chunks
    all_chunks: List[Dict[str, Any]] = []
    for file_path in files_to_index:
        if file_path.suffix.lower() == ".txt":
            chunks = load_text_file(file_path)
        else:
            chunks = load_pdf_file(file_path)
        all_chunks.extend(chunks)

    print(f"[Ingest] Extracted total of {len(all_chunks)} valid chunks.")
    if not all_chunks:
        print("[Ingest] No chunks matched length constraints. Aborting DB write.")
        return

    # 3. Setup persistent ChromaDB collection
    print(f"[Ingest] Initializing ChromaDB client at {config.CHROMA_PERSIST_DIR}...")
    chroma_client = chromadb.PersistentClient(path=str(config.CHROMA_PERSIST_DIR))
    
    # We specify cosine similarity metric for distance calculations
    collection = chroma_client.get_or_create_collection(
        name=config.CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    # 4. Generate local dense embeddings and upload to Chroma
    embedding_model = get_embedding_model()
    
    # Prepare batch structures
    documents: List[str] = []
    metadatas: List[Dict[str, Any]] = []
    ids: List[str] = []
    
    for c in all_chunks:
        documents.append(c["text"])
        metadatas.append(c["metadata"])
        ids.append(c["metadata"]["chunk_id"])

    print("[Ingest] Computing embeddings for text chunks...")
    embeddings = embedding_model.encode(
        documents,
        show_progress_bar=True,
        batch_size=32,
        normalize_embeddings=True  # Cosine similarity benefits from normalized embeddings
    )

    print(f"[Ingest] Upserting {len(ids)} chunks to ChromaDB...")
    # Convert numpy embeddings to a regular list of floats for ChromaDB
    embeddings_list = [emb.tolist() for emb in embeddings]
    
    collection.upsert(
        ids=ids,
        embeddings=embeddings_list,
        documents=documents,
        metadatas=metadatas
    )

    print(f"[Ingest] Success! Ingestion completed. Chunks registered: {collection.count()}")


if __name__ == "__main__":
    run_ingestion()
