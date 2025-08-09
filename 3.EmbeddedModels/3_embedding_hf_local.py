from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

documents = [
    "Berlin is the capital of Germany",
    "Washington, D.C. is the capital of United States",
    "Paris is the capital of France"
]

vector = embedding.embed_documents(documents)

print(str(vector))