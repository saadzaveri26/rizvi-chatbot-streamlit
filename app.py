# app.py
"""Main Streamlit application file."""

import streamlit as st
import os
import io # Needed for audio in memory
import random # For greeting variations

# Import functions from other modules
from config import knowledge_base # Import the knowledge base text
from vector_db import get_vectorstore
from llm_chains import get_llm, get_followup_llm, get_rag_chain, generate_followups
from voice_handler import text_to_audio, audio_to_text, get_speech_client # Import get_speech_client

# Import the audio recorder component
from audiorecorder import audiorecorder

# ========== STREAMLIT CONFIG ==========
st.set_page_config(
    page_title="AskRcoe 🎓", # Updated Title
    layout="wide",
    page_icon="🤖",
)

# --- CSS Styling ---
st.markdown("""
    <style>
    /* ... Your CSS styles ... */
    .main { background: linear-gradient(135deg, #141E30, #243B55); color: white; font-family: 'Poppins', sans-serif; }
    .stChatMessage { background: rgba(255,255,255,0.08); border-radius: 1rem; padding: 1rem; margin-bottom: 1rem; }
    .stAlert { border-radius: 0.5rem; border: 1px dashed #90CAF9; background-color: rgba(144, 202, 249, 0.1); color: #E3F2FD; padding: 0.75rem; margin-top: 0.5rem; }
    .stAlert a { color: #FFCDD2; text-decoration: underline; }
    .stButton>button { border-radius: 5px; padding: 5px 10px; margin: 0 5px; background-color: #4CAF50; color: white; border: none; cursor: pointer; }
    .stButton>button:hover { background-color: #45a049; }
    </style>
    """, unsafe_allow_html=True)


st.title("AskRcoe: Rizvi College of Engineering Chatbot 🤖") # Updated Title
st.caption("Ask me anything about the college via text or voice!")

# ========== API & CREDENTIALS (Using Secrets) ==========
google_api_key = None
google_keyfile_path = None # Use one variable for the path, whether local or container
api_key_configured = False
stt_configured = False # Flag for Speech-to-Text setup

try:
    # Check if running in Streamlit Cloud/Hugging Face (where st.secrets is populated from platform)
    secrets_available = hasattr(st, 'secrets')

    # --- Deployed Environment (Hugging Face / Streamlit Cloud) ---
    if secrets_available and "GCP_SA_KEY_JSON_CONTENT" in st.secrets:
        print("Attempting to load secrets from deployed environment...") # Debug
        # Check for Gemini API Key
        if "GOOGLE_API_KEY" in st.secrets:
             google_api_key = st.secrets["GOOGLE_API_KEY"]
             os.environ["GOOGLE_API_KEY"] = google_api_key
             api_key_configured = True
             print("Gemini API Key loaded from secrets.")

        # Check for STT Key File Content and Filename
        if "GOOGLE_APPLICATION_CREDENTIALS_FILENAME" in st.secrets:
            key_content = st.secrets["GCP_SA_KEY_JSON_CONTENT"]
            key_filename = st.secrets["GOOGLE_APPLICATION_CREDENTIALS_FILENAME"]
            google_keyfile_path = os.path.join(os.getcwd(), key_filename) # Path inside container/app dir

            # Write the key content to the file if it doesn't exist
            if not os.path.exists(google_keyfile_path):
                 try:
                     with open(google_keyfile_path, "w") as f:
                         f.write(key_content)
                     print(f"Google Cloud key file CREATED at: {google_keyfile_path}")
                     stt_configured = True
                 except Exception as write_error:
                     st.error(f"🚨 Failed to WRITE Google Cloud credentials file: {write_error}")
                     stt_configured = False
            else:
                 print(f"Google Cloud key file FOUND at: {google_keyfile_path}")
                 stt_configured = True # File exists

    # --- Local Environment (Using .streamlit/secrets.toml) ---
    else:
        print("Attempting to load secrets from local secrets.toml...") # Debug
        # Check local secrets file existence
        local_secrets_path = os.path.join(".streamlit", "secrets.toml")
        if os.path.exists(local_secrets_path):
            # Try reading Gemini key
            try:
                if st.secrets["GOOGLE_API_KEY"]:
                    google_api_key = st.secrets["GOOGLE_API_KEY"]
                    api_key_configured = True
                    print("Gemini API Key loaded from local secrets.toml.")
            except KeyError:
                 st.error("🚨 GOOGLE_API_KEY not found in local .streamlit/secrets.toml")
            except Exception as e:
                 st.error(f"Error reading GOOGLE_API_KEY from local secrets: {e}")


            # Try reading STT key filename and check file
            try:
                 # *** FIX: Check st.secrets for the FILENAME ***
                if "GOOGLE_APPLICATION_CREDENTIALS_FILENAME" in st.secrets:
                    key_filename_local = st.secrets["GOOGLE_APPLICATION_CREDENTIALS_FILENAME"]
                    # Assume key file is in the project root locally
                    if os.path.exists(key_filename_local):
                        google_keyfile_path = key_filename_local # Use the filename directly as path
                        stt_configured = True
                        print(f"Google Cloud key file FOUND locally at: {google_keyfile_path}")
                    else:
                        st.error(f"🚨 Local Google Cloud key file '{key_filename_local}' (from secrets.toml) not found in project root.")
                else:
                    st.error("🚨 GOOGLE_APPLICATION_CREDENTIALS_FILENAME not found in local .streamlit/secrets.toml")

            except KeyError:
                st.error("🚨 GOOGLE_APPLICATION_CREDENTIALS_FILENAME not found in local .streamlit/secrets.toml")
            except Exception as e:
                st.error(f"Error reading/checking STT key file locally: {e}")
        else:
             st.warning("Local secrets file (.streamlit/secrets.toml) not found.")


except Exception as e:
    st.error(f"General error accessing Streamlit secrets: {e}")

# Display final status warnings if configuration failed
if not api_key_configured:
     st.error("🚨 Google Gemini API Key is not configured.")
if not stt_configured:
     st.warning("Google Cloud credentials file not found or configured. Voice input disabled.")

# ========== SIDEBAR ==========
audio_segment = None
with st.sidebar:
    st.header("Controls")
    if st.button("Clear Chat History"):
        keys_to_clear = ['messages', 'follow_ups', 'user_input_trigger', 'stt_file_error_shown', 'processed_audio_len']
        for key in keys_to_clear:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()

    st.divider()
    st.header("🎙️ Voice Input")
    if stt_configured:
        st.write("Click below to record your question:")
        audio_segment = audiorecorder("Record", "Recording...")
    else:
        st.warning("Voice input disabled.")

# ========== MAIN CHAT INTERFACE ==========
st.divider()

if "messages" not in st.session_state: st.session_state.messages = []
if 'follow_ups' not in st.session_state: st.session_state.follow_ups = []
if 'user_input_trigger' not in st.session_state: st.session_state.user_input_trigger = None
if 'processed_audio_len' not in st.session_state: st.session_state.processed_audio_len = -1

# --- Initialize Google Cloud Speech Client (cached) ---
speech_client = None
if stt_configured and google_keyfile_path: # Ensure path is set
    speech_client = get_speech_client(google_keyfile_path)
    if not speech_client: stt_configured = False # Disable if client fails

# --- Process recorded audio ---
current_audio_len = len(audio_segment) if audio_segment is not None else -1
if stt_configured and speech_client and audio_segment is not None and current_audio_len > 1000 \
   and current_audio_len != st.session_state.processed_audio_len \
   and not st.session_state.user_input_trigger:

    with st.spinner("Transcribing audio..."):
        wav_byte_io = io.BytesIO()
        audio_segment.export(wav_byte_io, format="wav", parameters=["-ac", "1", "-sample_fmt", "s16"])
        audio_bytes_data = wav_byte_io.getvalue()

        transcribed_text = audio_to_text(audio_bytes_data, speech_client)
        st.session_state.processed_audio_len = current_audio_len # Mark as processed

        if transcribed_text:
            st.session_state.user_input_trigger = transcribed_text
            st.sidebar.success(f"Recognized: {transcribed_text}")
            st.rerun()

# --- Display chat history ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and "Based on the provided information, I cannot answer" in message["content"]:
            st.info("❓ For further assistance, contact the college:\n"
                    "- Email: info@eng.rizvi.edu.in\n"
                    "- Phone: 022–69778690")

# --- Display Follow-up Buttons ---
if st.session_state.follow_ups:
    st.markdown("---")
    cols = st.columns(len(st.session_state.follow_ups))
    temp_follow_ups = st.session_state.follow_ups[:]
    st.session_state.follow_ups = []

    for i, question in enumerate(temp_follow_ups):
        if cols[i].button(f"🤔 {question}", key=f"follow_up_{i}"):
            st.session_state.user_input_trigger = question
            st.rerun()

# --- Capture Text Input ---
text_input = st.chat_input("Ask about Rizvi College...")
if text_input and not st.session_state.user_input_trigger:
    st.session_state.user_input_trigger = text_input

# --- Process Input and Generate Response ---
if api_key_configured and st.session_state.user_input_trigger:
    user_input = st.session_state.user_input_trigger
    st.session_state.user_input_trigger = None

    st.session_state.messages.append({"role": "user", "content": user_input})
    # Display handled by history loop on rerun

    simple_greetings = ["hello", "hi", "hey", "greetings", "good morning", "good afternoon", "good evening"]
    is_simple_greeting = any(greeting in user_input.lower().strip(".!? ") for greeting in simple_greetings) and len(user_input) < 25
    trigger_rerun = False

    if is_simple_greeting:
        answer = random.choice([
            "Hello there! How can I help you with Rizvi College today?",
            "Hi! What would you like to know about Rizvi College?",
            "Greetings! Ask me anything about Rizvi College."
        ])
        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.session_state.follow_ups = []
        trigger_rerun = True
    else:
        with st.spinner("Thinking..."):
            try:
                vectorstore = get_vectorstore(google_api_key, knowledge_base)
                rag_llm = get_llm(google_api_key)
                followup_llm = get_followup_llm(google_api_key)
                rag_chain = get_rag_chain(vectorstore, rag_llm)

                answer = rag_chain.invoke(user_input)
                cannot_answer_message = "Based on the provided information, I cannot answer that question."
                is_refusal = cannot_answer_message in answer
                if not answer or answer.strip() == "" or ("cannot answer" in answer.lower() and not is_refusal):
                     answer = cannot_answer_message
                     is_refusal = True

                st.session_state.messages.append({"role": "assistant", "content": answer})

                if not is_refusal and followup_llm:
                    st.session_state.follow_ups = generate_followups(followup_llm, user_input, answer)
                else:
                     st.session_state.follow_ups = []

                trigger_rerun = True

            except Exception as e:
                st.error(f"An error occurred: {e}")
                error_message = f"Sorry, an error occurred: {e}"
                st.session_state.messages.append({"role": "assistant", "content": error_message})
                st.info("Contact info:\nEmail: info@eng.rizvi.edu.in\nPhone: 022–69778690")
                st.session_state.follow_ups = []
                trigger_rerun = True

    if trigger_rerun:
        st.rerun()

elif not api_key_configured and hasattr(st, 'secrets'):
    st.warning("Gemini API Key is not configured.")

if not stt_configured and hasattr(st, 'secrets'):
     st.warning("Google Cloud STT not configured. Voice input disabled.")