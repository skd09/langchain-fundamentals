from langchain_core.documents import Document
from langchain_community.document_loaders import CSVLoader
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

model = ChatOllama(model = "qwen3:4b-instruct")

loader = CSVLoader(file_path='docs/sample.csv')
docs = loader.load()

print(len(docs))
print(docs[0].page_content)
print(docs[0].metadata)


