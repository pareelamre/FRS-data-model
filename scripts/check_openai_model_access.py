import os
import openai

API_KEY = os.getenv("OPENAI_API_KEY", "")
if not API_KEY:
    raise RuntimeError("OPENAI_API_KEY is not set in the environment.")
openai.api_key = API_KEY

try:
    models = openai.models.list()
    available = [m.id for m in models.data if "gpt-4" in m.id or "gpt-3" in m.id]
    print("Available GPT-3/4 models:", available)
except Exception as e:
    print("Error:", e) 