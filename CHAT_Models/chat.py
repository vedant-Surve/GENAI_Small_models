from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

model = init_chat_model(
    "openai/gpt-oss-120b",
    model_provider="groq",
    temperature=0.9,
    max_tokens=1024,
)

response = model.invoke("Write a song on AI")
print(response.content)