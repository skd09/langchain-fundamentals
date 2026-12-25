from langchain_ollama import ChatOllama

model = ChatOllama(model = "qwen3:4b-instruct")

result = model.invoke("What is the Captial of Canada?")

print(result.content)