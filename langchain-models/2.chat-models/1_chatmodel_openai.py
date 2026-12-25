from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

model = ChatOpenAI(model = "gpt-4o", temperature = 0.7, max_completion_tokens = 100)

result = model.invoke("What is the Capital of Canada?")

print(result.content)