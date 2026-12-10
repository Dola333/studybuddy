import os
from openai import OpenAI

client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url="https://api.groq.com/openai/v1")
for m in client.models.list():
    print(m.id)