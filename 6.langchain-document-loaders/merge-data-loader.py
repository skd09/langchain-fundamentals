from langchain_core.documents import Document
from langchain_community.document_loaders import MergedDataLoader, PyPDFLoader, TextLoader, DirectoryLoader
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

model = ChatOllama(model = "qwen3:4b-instruct")

pdf_loader = DirectoryLoader(
    path='docs',
    glob='*.pdf',
    loader_cls=PyPDFLoader
)

txt_loader = DirectoryLoader(
    path='docs',
    glob='*.txt',
    loader_cls=TextLoader
)
docs = pdf_loader.load() + txt_loader.load()

for doc in docs:
    print(doc.metadata)


