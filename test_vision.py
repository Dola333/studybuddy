import base64, os, sys
from openai import OpenAI

model = sys.argv[1]
img = base64.b64encode(open("cak-recipe.jpg", "rb").read()).decode()
client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url="https://api.groq.com/openai/v1")
try:
    r = client.chat.completions.create(
        model=model,
        max_tokens=300,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": "What is in this image? Answer in one sentence."},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img}},
        ]}],
    )
    print("WORKS:", r.choices[0].message.content)
except Exception as e:
    resp = getattr(e, "response", None)
    print("FAILED:", resp.text[:300] if resp is not None else e)