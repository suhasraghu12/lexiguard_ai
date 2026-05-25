"""
evaluator.py
------------
LLM-as-judge faithfulness evaluator. Parses generated answers into individual claims,
queries Gemini to verify if each claim is directly supported by the context,
and computes a faithfulness score from 0.0 to 1.0 along with flagged claims.
"""

import os
import json
from typing import List, Dict, Any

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



def format_context_for_judge(chunks: List[Dict[str, Any]]) -> str:
    """
    Formats the context chunks in a clean structured format for the judge prompt.
    """
    context_blocks = []
    for chunk in chunks:
        cid = chunk["chunk_id"]
        meta = chunk["metadata"]
        text = chunk["text"]
        
        block = (
            f"Chunk ID: {cid}\n"
            f"Section Reference: {meta.get('section', 'N/A')}\n"
            f"Context Text:\n{text}\n"
            f"---"
        )
        context_blocks.append(block)
    
    return "\n\n".join(context_blocks)


def evaluate_faithfulness(answer: str, retrieved_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Evaluates the faithfulness of a generated answer using Gemini as a structured JSON judge.
    Returns the computed score, a list of claims with their individual verdicts, and flagged claims.
    """
    # Dynamic configuration safeguard
    configure_gemini()

    # Safeguard for empty cases
    if not answer or answer.strip() == "Not found in the provided documents.":
        return {
            "faithfulness_score": 1.0,
            "claims": [],
            "flagged_claims": [],
            "status": "skipped"
        }

    if not retrieved_chunks:
        return {
            "faithfulness_score": 0.0,
            "claims": [{
                "claim": answer,
                "verdict": "no",
                "reasoning": "No retrieved context was provided to support this claim."
            }],
            "flagged_claims": [{
                "claim": answer,
                "verdict": "no",
                "reasoning": "No retrieved context was provided to support this claim."
            }],
            "status": "failed_no_context"
        }

    # Format the retrieved legal chunks
    context_text = format_context_for_judge(retrieved_chunks)

    # Instruct the model to return structured JSON
    prompt = f"""You are a rigorous, unbiased legal audit judge.
Your task is to evaluate the faithfulness of a generated answer against the retrieved legal context chunks.
You must determine if every individual factual claim made in the generated answer is directly, explicitly, and fully supported by the retrieved context.

SPECIAL INSTRUCTION FOR SCENARIO-BASED ANSWERS:
If the generated answer applies the legal definitions, rules, or principles from the retrieved chunks to the facts of a scenario described in the user's query, the claim is considered supported ("yes") as long as:
1. The application is logically correct according to the retrieved chunks.
2. The scenario facts are assumed to be true as stated in the query.
3. No external laws, assumptions, or legal concepts not in the chunks are introduced.
Do not mark a claim as "no" simply because the retrieved chunks do not mention the specific scenario names, entities, or objects (e.g. "Rahul", "watch") present in the query.

INSTRUCTIONS:
1. Carefully read the retrieved legal context chunks.
2. Split the generated answer into its individual factual claims/sentences.
3. For each claim, determine a verdict:
   - "yes": If the claim is directly, explicitly, and fully supported by the retrieved chunks.
   - "no": If the claim is unsupported, partially unsupported, makes an external assumption, extrapolates beyond the text, or contradicts the retrieved chunks. Even a small unmentioned detail makes the verdict "no".
4. Provide a clear, objective reasoning for each claim's verdict, referencing specific chunk_ids.
5. Return your evaluation strictly in the following JSON format:

{{
  "claims": [
    {{
      "claim": "The exact sentence or factual claim from the answer",
      "verdict": "yes" or "no",
      "reasoning": "Explanation referencing specific chunk_ids or stating what is missing"
    }}
  ]
}}

---
RETRIEVED LEGAL CONTEXT CHUNKS:
{context_text}
---
GENERATED ANSWER TO EVALUATE:
{answer}
---

Provide your JSON response below:"""

    try:
        model = genai.GenerativeModel(config.JUDGE_MODEL)
        
        # Enforce structured JSON response
        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=config.JUDGE_TEMPERATURE,
                response_mime_type="application/json"
            )
        )
        
        # Parse the structured JSON response
        raw_response = response.text.strip()
        eval_data = json.loads(raw_response)
        
        claims = eval_data.get("claims", [])
        
        if not claims:
            return {
                "faithfulness_score": 1.0,
                "claims": [],
                "flagged_claims": [],
                "status": "empty_claims_from_judge"
            }

        # Calculate scores
        total_claims = len(claims)
        supported_claims = sum(1 for c in claims if c.get("verdict", "").lower() == "yes")
        faithfulness_score = supported_claims / total_claims if total_claims > 0 else 1.0
        
        # Extract flagged (unsupported) claims
        flagged_claims = [c for c in claims if c.get("verdict", "").lower() == "no"]
        
        return {
            "faithfulness_score": float(faithfulness_score),
            "claims": claims,
            "flagged_claims": flagged_claims,
            "status": "success"
        }

    except json.JSONDecodeError as e:
        print(f"[Evaluator] Failed to parse JSON response from judge: {str(e)}")
        # Fallback in case of JSON failures
        return {
            "faithfulness_score": 0.0,
            "claims": [{
                "claim": "JSON parsing failure on judge verdict",
                "verdict": "no",
                "reasoning": f"Failed to parse LLM-as-judge response: {str(e)}"
            }],
            "flagged_claims": [{
                "claim": "JSON parsing failure on judge verdict",
                "verdict": "no",
                "reasoning": f"Failed to parse LLM-as-judge response: {str(e)}"
            }],
            "status": "json_parse_error"
        }
    except Exception as e:
        print(f"[Evaluator] Error in faithfulness evaluation: {str(e)}")
        return {
            "faithfulness_score": 0.0,
            "claims": [],
            "flagged_claims": [],
            "status": f"error: {str(e)}"
        }


if __name__ == "__main__":
    # Small self-test of the evaluator
    print("\n--- Legal RAG Evaluator Testing Mode ---")
    
    # Mocking data to test parsing and calculation without live API calls if not configured
    mock_retrieved_chunks = [
        {
            "chunk_id": "ipc_sample_SECTION_302_2_0",
            "metadata": {"section": "SECTION_302"},
            "text": "SECTION 302: Punishment for murder. Whoever commits murder shall be punished with death, or imprisonment for life, and shall also be liable to fine."
        }
    ]
    
    mock_faithful_answer = "Whoever commits murder under Section 302 shall be punished with death or life imprisonment [ipc_sample_SECTION_302_2_0]. They are also liable to a fine [ipc_sample_SECTION_302_2_0]."
    mock_unfaithful_answer = "Whoever commits murder is punished with 7 years of jail. They can also be released on simple probation if they pay a small fee."

    if not os.environ.get("GOOGLE_API_KEY"):
        print("[Evaluator] GOOGLE_API_KEY not configured. Skipping active API judge evaluation test.")
        # Local validation demonstration
        print("\nDemonstrating score calculations with mock values:")
        mock_claims = [
            {"claim": "Whoever commits murder under Section 302 shall be punished with death or life imprisonment", "verdict": "yes", "reasoning": "Supported by SECTION_302"},
            {"claim": "They are also liable to a fine", "verdict": "yes", "reasoning": "Supported by SECTION_302"}
        ]
        score = sum(1 for c in mock_claims if c["verdict"] == "yes") / len(mock_claims)
        print(f"Mock Faithful Answer Score: {score} (Expected: 1.0)")
    else:
        print("Running live evaluator test with faithful answer...")
        res_faithful = evaluate_faithfulness(mock_faithful_answer, mock_retrieved_chunks)
        print("Faithful Answer Results:")
        print(json.dumps(res_faithful, indent=2))
        
        print("\nRunning live evaluator test with unfaithful answer...")
        res_unfaithful = evaluate_faithfulness(mock_unfaithful_answer, mock_retrieved_chunks)
        print("Unfaithful Answer Results:")
        print(json.dumps(res_unfaithful, indent=2))
