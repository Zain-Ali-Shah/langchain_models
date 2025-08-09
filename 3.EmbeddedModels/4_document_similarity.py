from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

documents = [
    "Steve Smith is an Australian cricketer known for his unorthodox batting style and consistency.",
    "Ricky Ponting is a former Australian captain famous for his leadership and aggressive stroke play.",
    "Don Bradman, also known as 'The Don', is regarded as the greatest batsman in cricket history.",
    "David Warner is known for his explosive batting and match-winning innings.",
    "Mitchell Johnson is an Australian fast bowler known for his lethal yorkers and pace."
]

query = "Tell me about Johnson"

doc_embeddings = embedding.embed_documents(documents)
query_embedding = embedding.embed_query(query)

scores = cosine_similarity([query_embedding], doc_embeddings)

print(query)
print(documents[np.argmax(scores)])
print(f"Similarity score is: {np.max(scores)}")