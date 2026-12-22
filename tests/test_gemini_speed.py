import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

model = os.getenv("GEMINI_MODEL")

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=types.HttpOptions(
        timeout=45000,
        retry_options=types.HttpRetryOptions(
            attempts=1
        )
    )
)

print(f"Testing model: {model}")

start = time.perf_counter()

response = client.models.generate_content(
    model=model,
    contents=(
    "Explain self-attention in exactly three complete sentences. "
    "Ensure the response is not cut off."
    ),
    config=types.GenerateContentConfig(
        max_output_tokens=500,
        thinking_config=types.ThinkingConfig(
            thinking_level=types.ThinkingLevel.LOW
        )
    )
)

elapsed = time.perf_counter() - start

print("\nResponse:")
print(response.text)
print(f"\nResponse time: {elapsed:.2f} seconds")