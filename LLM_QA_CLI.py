#!/usr/bin/env python3
"""
LLM_QA_CLI_Refactor.py
Simple CLI to preprocess a question and call a Hugging Face LLM,
refactored for clearer structure and output (Streamlit-style CLI).
"""

import os, sys, string, json, requests
import argparse

# ==========================================
# 1. CONFIGURATION
# ==========================================
# WARNING: DO NOT commit your actual API key. Use environment variables
# or a secure method for real applications.
HF_API_KEY = os.getenv("HF_API_KEY") # <--- CHANGE THIS or set environment variable
HF_MODEL = "google/gemma-7b-it"
HF_API_URL = f"https://api-inference.huggingface.co/models/{HF_MODEL}"

# ==========================================
# 2. CORE LOGIC FUNCTIONS
# ==========================================

def preprocess_question(text):
    """Cleans and tokenizes the input text."""
    # st.write("## 🔎 Preprocessing") # Streamlit concept, translated to print headers
    print("## 🔎 Preprocessing")
    
    # 1. Strip whitespace and convert to lowercase
    text = text.strip().lower()
    
    # 2. Remove punctuation
    text_no_punct = text.translate(str.maketrans('', '', string.punctuation))
    
    # 3. Tokenize and re-join
    tokens = text_no_punct.split()
    processed_text = ' '.join(tokens)
    
    return {
        'original': text,
        'tokens': tokens,
        'processed': processed_text
    }


def build_llm_prompt(processed_question):
    """Constructs the prompt for the LLM."""
    print("## 📝 Prompt Generation")
    
    # Using a simple prompt template
    prompt = (
        f"You are an assistant. Answer concisely.\n\n"
        f"Question: {processed_question}\n\n"
        f"Answer:"
    )
    
    return prompt


def query_huggingface_api(prompt, api_key, api_url):
    """Sends the prompt to the Hugging Face Inference API."""
    print("## ☁️ Querying Hugging Face API")
    
    if api_key == "PASTE-YOUR-HF-TOKEN-HERE" or not api_key:
        print("⚠️ Warning: API key is not set. Returning a mock answer.")
        return {'answer': 'MOCK ANSWER: Please set a valid HF_API_KEY in the script or environment.', 'raw': {}}
        
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    # Parameters for the generation
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 200,
            "return_full_text": False # Only return the new generated text
        }
    }

    try:
        resp = requests.post(api_url, headers=headers, json=payload, timeout=30)
        resp.raise_for_status() # Raise an exception for bad status codes (4xx or 5xx)

        data = resp.json()

        # The API returns a list with {'generated_text': "..."}
        if isinstance(data, list) and len(data) > 0 and "generated_text" in data[0]:
            # The generated_text should only contain the answer due to return_full_text=False
            return {'answer': data[0]["generated_text"].strip(), 'raw': data}
        
        # Fallback for unexpected data structure
        return {'answer': json.dumps(data), 'raw': data}

    except requests.exceptions.RequestException as e:
        print(f"❌ API Request Error: {e}")
        return {'answer': f"ERROR: Failed to connect or receive valid response from API. {e}", 'raw': {}}


# ==========================================
# 3. CLI APPLICATION FLOW
# ==========================================

def run_qa_pipeline(question):
    """The main pipeline function, similar to Streamlit's main block."""
    
    print("\n" + "="*50)
    print(f"  🧠 LLM QA CLI Refactor - Using Model: {HF_MODEL}")
    print("="*50 + "\n")
    print(f"**Input Question:** \"{question.strip()}\"")
    
    # 1. Preprocessing
    pre_result = preprocess_question(question)
    
    print("\n**Processed Question Details:**")
    print(json.dumps(pre_result, indent=2))
    
    # 2. Prompt Building
    prompt = build_llm_prompt(pre_result['processed'])
    
    print("\n**Final Prompt Sent to LLM:**")
    print("-" * 25)
    print(prompt.replace('\n', '\n| ')) # Print prompt with line markers for clarity
    print("-" * 25)
    
    # 3. API Call
    api_response = query_huggingface_api(
        prompt,
        api_key=HF_API_KEY,
        api_url=HF_API_URL
    )
    
    # 4. Output Results
    print("\n" + "="*20 + " **FINAL ANSWER** " + "="*20)
    print(api_response.get('answer', 'No answer received.'))
    print("="*56 + "\n")


def main():
    """Handles command line arguments and initiates the pipeline."""
    parser = argparse.ArgumentParser(
        description="Simple CLI to query a Hugging Face LLM."
    )
    
    # Add an argument for the question, making it required
    parser.add_argument(
        'question',
        type=str,
        nargs='?', # Allows question to be provided via input() if not a positional arg
        default=None,
        help='The question to ask the LLM.'
    )
    
    args = parser.parse_args()

    q = args.question
    
    # If no question is passed via argument, prompt the user (like the original script)
    if not q:
        print("=== LLM_QA_CLI (Hugging Face) ===")
        q = input("Enter your question: \n> ")

    if not q or not q.strip():
        print("No question entered. Exiting.")
        sys.exit(0)

    # Run the main pipeline
    run_qa_pipeline(q)


if __name__ == '__main__':
    main()