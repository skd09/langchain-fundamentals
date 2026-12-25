from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()


embedding = OpenAIEmbeddings(model = "text-embedding-3-small", dimensions=32)

documents = [
    "Ottawa is the Capital of Canada",
    "Delhi is the Capital of India",
    "Victoria is the Capital of British Columbia"
]

result = embedding.embed_documents(documents)

print(str(result))