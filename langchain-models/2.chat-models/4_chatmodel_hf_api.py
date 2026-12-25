from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen3-30B-A3B-Instruct-2507",
    task="text-generation",
)

model = ChatHuggingFace(llm=llm)

result = model.invoke("What is the Capital of Canada?")

print(result.content)