
import os

# Store Hugging Face model files on D drive
os.environ["HF_HOME"] = "D:/huggingface_cache"

from langchain_huggingface import HuggingFaceEmbeddings

# Load the embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Convert text into an embedding vector
text = ["I love Gen AI that's the reason I am learning it",
        "I am learning Gen AI because I like genrative ai"]
vector = embeddings.embed_documents(text)

print("Text:", text[0],text[1])
print("Vector:", vector[0],vector[1])
print("Vector dimensions:", len(vector[0]),len(vector[1]))
