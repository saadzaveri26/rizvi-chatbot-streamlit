import google.generativeai as genai
import os

# --- IMPORTANT: Replace with your actual API key ---
YOUR_API_KEY = "AIzaSyBdIXFJsF_KbyFD90FjXGSwqsk7wzWDJvc"

try:
    genai.configure(api_key=YOUR_API_KEY)

    print("\n✅ Available models supporting 'generateContent':")
    print("-" * 45)
    
    count = 0
    # Iterate through the available models
    for model in genai.list_models():
        # Check if the model supports the 'generateContent' method (used by chatbots)
        if 'generateContent' in model.supported_generation_methods:
            print(f"- {model.name}")
            count += 1
            
    if count == 0:
        print("No models found supporting 'generateContent'. Check your API key or project settings.")

except Exception as e:
    print(f"\n❌ An error occurred: {e}")
    print("Please ensure your API key is correct and the 'Generative Language API' is enabled in your Google Cloud project.")

print("-" * 45)