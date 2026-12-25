from langchain_huggingface import HuggingFaceEmbeddings


embedding = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-MiniLM-L6-v2")

text = "Ottawa is the Capital of Canada"

result = embedding.embed_query(text)

print(str(result))