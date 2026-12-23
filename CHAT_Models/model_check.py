#To check How many model are avaulable freely on your GROQ account!!
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq()
models = client.models.list()

print("Available Models on your Groq Account:")
for m in models.data:
    print(f"- {m.id}")