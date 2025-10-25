# voice_handler.py
"""Handles Speech-to-Text (using Google Cloud) and Text-to-Speech (using gTTS)."""

import streamlit as st
import io
import os
from gtts import gTTS

# Import Google Cloud Speech client library
from google.cloud import speech
from google.oauth2 import service_account # To load credentials from file

# --- Text-to-Speech (Remains the same) ---
def text_to_audio(text: str):
    """Converts text to an in-memory MP3 audio file."""
    try:
        tts = gTTS(text=text, lang='en', tld='co.in')
        audio_fp = io.BytesIO()
        tts.write_to_fp(audio_fp)
        audio_fp.seek(0)
        return audio_fp
    except Exception as e:
        st.error(f"Error in text-to-speech: {e}")
        return None

# --- Speech-to-Text (Updated for Google Cloud) ---
# --- FIX: Use cache_resource for client objects ---
@st.cache_resource
def get_speech_client(key_file_path: str):
    """Creates and returns a Google Cloud Speech client authenticated with the key file."""
    try:
        # Explicitly create credentials from the service account file
        credentials = service_account.Credentials.from_service_account_file(key_file_path)
        client = speech.SpeechClient(credentials=credentials)
        print("Google Cloud Speech client created successfully.") # Debug print
        return client
    except Exception as e:
        st.error(f"Failed to create Google Cloud Speech client from key file '{key_file_path}': {e}")
        st.warning("Ensure the key file exists and the path in secrets.toml is correct.")
        return None

# voice_handler.py (relevant function)

def audio_to_text(audio_wav_data: bytes, client: speech.SpeechClient):
    """Converts in-memory WAV audio data (bytes) to text using Google Cloud Speech-to-Text."""
    if not client:
        # ... (error handling) ...
        return None

    try:
        # Prepare audio content - This expects bytes, which is now correct
        audio_content = speech.RecognitionAudio(content=audio_wav_data)

        # Configure the request
        config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16, # Should be WAV
            language_code="en-IN",
            enable_automatic_punctuation=True
        )

        # ... (rest of the function: send request, process response) ...

    # ... (exception handling) ...

        # Send the request
        print("Sending audio to Google Cloud Speech-to-Text...")
        response = client.recognize(config=config, audio=audio_content)
        print("Received response from Google Cloud.")

        # Process the response
        if response.results and response.results[0].alternatives:
            transcript = response.results[0].alternatives[0].transcript
            print(f"Transcript: {transcript}")
            return transcript
        else:
            st.sidebar.warning("Could not transcribe the audio (no results returned).")
            return None

    except Exception as e:
        st.sidebar.error(f"Google Cloud Speech-to-Text error: {e}")
        return None