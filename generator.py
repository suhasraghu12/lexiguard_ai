"""
generator.py
------------
Citation-aware answer generator that prompts Gemini to answer the user query
using only the provided context chunks. Ensures every sentence contains inline
citations referring to the source chunk_id.
"""

import os
import re
from typing import List, Dict, Any, Tuple

from dotenv import load_dotenv
import google.generativeai as genai

import config

# Load environment variables
load_dotenv()

def configure_gemini() -> None:
    """
    Ensures that the Gemini API is correctly configured with the latest API key from the environment.
    """
    load_dotenv(override=True)
    google_api_key = os.environ.get("GOOGLE_API_KEY", config.GOOGLE_API_KEY)
    if google_api_key:
        genai.configure(api_key=google_api_key)
    else:
        print("[Generator] Warning: GOOGLE_API_KEY environment variable is not set. API calls will fail.")



def format_context(chunks: List[Dict[str, Any]]) -> str:
    """
    Formats retrieved chunks into a clear text structure to include in the LLM prompt.
    """
    context_blocks = []
    for chunk in chunks:
        cid = chunk["chunk_id"]
        meta = chunk["metadata"]
        text = chunk["text"]
        
        block = (
            f"Chunk ID: {cid}\n"
            f"Document: {meta.get('doc_name', 'N/A')} | Section: {meta.get('section', 'N/A')} | Page: {meta.get('page_number', 1)}\n"
            f"Text:\n{text}\n"
            f"---"
        )
        context_blocks.append(block)
    
    return "\n\n".join(context_blocks)


def extract_cited_chunk_ids(answer: str, retrieved_chunks: List[Dict[str, Any]]) -> List[str]:
    """
    Extracts valid chunk IDs from bracketed citations in the answer (e.g., [chunk_id])
    and validates them against the list of retrieved chunks.
    """
    # Regex to find bracketed patterns like [ipc_sample_SECTION_302_2_0]
    raw_citations = re.findall(r'\[([a-zA-Z0-9_\-\.]+)\]', answer)
    
    valid_ids = {c["chunk_id"] for c in retrieved_chunks}
    extracted_citations = []
    
    for citation in raw_citations:
        if citation in valid_ids and citation not in extracted_citations:
            extracted_citations.append(citation)
            
    return extracted_citations


def generate_answer(query: str, retrieved_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Generates a citation-aware answer for the user query using retrieved context chunks.
    Guarantees strict constraints on hallucination and formatting.
    """
    # Dynamic configuration safeguard
    configure_gemini()

    # Handle empty context gracefully
    if not retrieved_chunks:
        return {
            "answer": "Not found in the provided documents.",
            "citations": [],
            "status": "empty_context"
        }

    # Format the retrieved chunks for the prompt
    context_text = format_context(retrieved_chunks)

    # Construct the instruction system prompt
    prompt = f"""You are a highly precise, citation-aware legal assistant.
Your task is to answer the user query based strictly and only on the retrieved legal chunks provided below.

CRITICAL RULES:
1. Analyze and answer the query by applying the rules, definitions, and principles explicitly stated in the retrieved chunks to the facts of the user's scenario or query. Do not introduce any external legal concepts or laws not mentioned in the chunks.
2. Answer as much of the query as possible using the retrieved chunks. For any part of the query that cannot be answered using the retrieved chunks, do not speculate or extrapolate; simply address the supported aspects. If absolutely no part of the query can be answered using the retrieved chunks, you must respond with EXACTLY: "Not found in the provided documents." (do not write any other explanation, disclaimer, or pleasantry).
3. Every single sentence of your response MUST conclude with an inline citation referring to the chunk_id of the chunk that supports it, formatted in brackets. For example: [chunk_id].
4. Multiple citations can be used at the end of a sentence if it draws facts from multiple chunks, like: [chunk_1][chunk_2].
5. Do not reference external laws, facts, or assumptions. Focus on mapping the user's scenario directly to the retrieved statutory text.
6. Do not include introductory phrases like "Based on the chunks provided..." or "According to the legal text...". Go straight to the point.
7. Maintain extreme factual accuracy and legal rigor.

---
RETRIEVED LEGAL CHUNKS:
{context_text}
---

USER QUERY:
{query}

YOUR ANSWER:"""

    try:
        model = genai.GenerativeModel(config.GENERATION_MODEL)
        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=config.GENERATION_TEMPERATURE,
                max_output_tokens=config.MAX_OUTPUT_TOKENS,
            )
        )
        
        answer = response.text.strip()
        
        # Extract valid cited chunk IDs
        cited_ids = extract_cited_chunk_ids(answer, retrieved_chunks)
        
        # Check if the model triggered a "Not found" response or if no valid citations were generated
        is_not_found = "Not found in the provided documents." in answer
        
        if is_not_found or not cited_ids:
            return {
                "answer": "Not found in the provided documents.",
                "citations": [],
                "status": "not_found"
            }
            
        return {
            "answer": answer,
            "citations": cited_ids,
            "status": "success"
        }

    except Exception as e:
        print(f"[Generator] Error calling Gemini API: {str(e)}")
        return {
            "answer": f"Error generating answer: {str(e)}",
            "citations": [],
            "status": "error"
        }


if __name__ == "__main__":
    # Small test module
    import json
    from retriever import HybridRetriever
    
    print("\n--- Legal RAG Generator Testing Mode ---")
    
    # Simple check for API key
    if not os.environ.get("GOOGLE_API_KEY"):
        print("[Generator] Error: GOOGLE_API_KEY environment variable not found. Please set it to run generation test.")
    else:
        retriever = HybridRetriever()
        query = "What is the punishment for committing theft?"
        
        print(f"Query: {query}")
        print("Retrieving context...")
        chunks = retriever.retrieve(query, top_k=3)
        
        print("Generating answer...")
        result = generate_answer(query, chunks)
        print("\nGenerated Result:")
        print(json.dumps(result, indent=2))
