from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = OpenAIEmbeddings(model="text-embedding-3-large", dimensions=32)

documents = [
    "Berlin is the capital of Germany",
    "Washington, D.C. is the capital of United States",
    "Paris is the capital of France"
]

result = embedding.embed_documents(documents)

print(str(result))