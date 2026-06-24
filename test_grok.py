import os
import requests
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GROK_API_KEY")
print("API KEY LOADED:", api_key[:10] + "...")  # safer print

url = "https://api.groq.com/openai/v1/chat/completions"

headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json"
}

payload = {
    "model": "llama-3.1-8b-instant",  # Groq supported model
    "messages": [
        {"role": "user", "content": "Hello, explain RAG in simple words"}
    ]
}

response = requests.post(url, headers=headers, json=payload)

print(response.status_code)
print(response.text)