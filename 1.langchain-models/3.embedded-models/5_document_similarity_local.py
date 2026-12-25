from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

embedding = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-MiniLM-L6-v2")

documents = [
    "Canada has the longest coastline on Earth—over 202,080 km (and some estimates put it over 243,000 km) touching the Atlantic, Pacific, and Arctic Oceans.",
    "Canada holds more lakes than the rest of the world combined, accounting for roughly 20% of Earth's fresh water.",
    "Canada leads global maple syrup production, with Quebec driving the lion's share of supply.",
    "English and French are both official languages in Canada at the federal level.",
    "Letters sent to Santa using the postal code H0H 0H0 are processed by Canada Post."
]

query = 'Fact about Canada population'

doc_embedding = embedding.embed_documents(documents)
query_embedding = embedding.embed_query(query)

scores = cosine_similarity([query_embedding], doc_embedding)[0]

index, score = sorted(list(enumerate(scores)), key=lambda x:x[1])[-1]

print(query)
print(documents[index])
print("Similarity score is ", score)