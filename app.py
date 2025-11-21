# app.py - Streamlit UI for LLM QA
import os, string, json, requests, streamlit as st

# --- CONFIGURATION ---
HF_API_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
HF_API_URL = f"https://api-inference.huggingface.co/models/{HF_API_MODEL}"

st.set_page_config(page_title="LLM Q&A (Hugging Face)", layout="centered")
st.title("LLM Question & Answering — Mistral 7B Instruct")

def preprocess(text):
    """Applies basic preprocessing to the user's question."""
    # 1. Lowercasing and strip whitespace
    text = text.strip().lower()
    # 2. Punctuation removal
    text = text.translate(str.maketrans('', '', string.punctuation))
    # 3. Tokenization (by splitting)
    tokens = text.split()
    return {'original': text, 'tokens': tokens, 'processed': ' '.join(tokens)}

def build_prompt(processed_question):
    """Constructs a prompt tailored for instruction-tuned models."""
    # Using an instruction template for better results from models like Mistral
    return f"You are a helpful, concise assistant. Answer the user's question directly.\\n\\nQuestion: {processed_question}"

def send_to_huggingface(prompt, api_token=None):
    """Sends the prompt to the Hugging Face Inference API."""
    
    # Check for API Token
    if not api_token:
        # NOTE: Using environment variable HF_API_KEY for security
        api_token = os.environ.get('HF_API_KEY')
        if not api_token:
            return {'answer': 'MOCK ANSWER: Hugging Face API Token (HF_API_KEY) not found in environment.', 'raw': {}}
    
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json"
    }
    
    # The payload structure for the Text Generation Inference API
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 256,
            "return_full_text": False,
            "temperature": 0.1
        }
    }
    
    # Use the globally defined URL with the updated model
    response = requests.post(HF_API_URL, headers=headers, json=payload, timeout=30)
    
    # Raise the error if status code is 4xx or 5xx
    response.raise_for_status() 
    
    data = response.json()
    
    # Hugging Face Inference API returns a list of outputs
    if isinstance(data, list) and len(data) > 0 and 'generated_text' in data[0]:
        answer = data[0]['generated_text'].strip()
        return {'answer': answer, 'raw': data}
    
    return {'answer': "Error: Could not parse response text.", 'raw': data}

# --- STREAMLIT UI ---

with st.form("qa_form"):
    user_q = st.text_area("Enter your question", height=120)
    submitted = st.form_submit_button("Ask")

if submitted:
    if not user_q.strip():
        st.error("Please enter a question.")
    else:
        # 1. Preprocess
        processed = preprocess(user_q)
        st.subheader("Processed Question")
        st.json({
            "Original": user_q,
            "Tokens (punc. removed)": processed['tokens'],
            "Processed for LLM": processed['processed']
        })
        
        # 2. Build Prompt
        prompt = build_prompt(processed['processed'])
        st.subheader("Prompt Sent to LLM (preview)")
        st.code(prompt)
        
        # 3. Call API
        try:
            # We fetch the key here, it will be None if not set
            api_token = os.environ.get('HF_API_KEY') 
            result = send_to_huggingface(prompt, api_token=api_token)
            
            st.subheader("LLM Response (raw)")
            st.json(result.get('raw'))
            
            st.subheader("Answer")
            # Using st.markdown to preserve LLM formatting (e.g., bullet points)
            st.markdown(result.get('answer')) 
            
        except requests.exceptions.HTTPError as e:
            st.error(f"HTTP API Error ({e.response.status_code}): Check your API Token and ensure the model ID ({HF_API_MODEL}) is correct and accessible.")
            st.code(e.response.text) # Display API message
        except Exception as e:
            st.error(f"An unexpected error occurred: {e}")

st.markdown("---")
st.write("Current Model: `mistralai/Mistral-7B-Instruct-v0.3` (Hugging Face Inference API)")