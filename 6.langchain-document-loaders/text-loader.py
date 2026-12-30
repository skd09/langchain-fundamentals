from langchain_community.document_loaders import TextLoader
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from pathlib import Path

BASE_DIR = Path(__file__).parent
model = ChatOllama(model = "qwen3:4b-instruct")

loader = TextLoader(file_path= BASE_DIR / 'docs'/ 'doc.txt', encoding='UTF-8')
docs = loader.load()

prompt = PromptTemplate(
    template='Write a summary for the following poem - \n {poem}',
    input_variables=['poem']
)

parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({'poem': docs[0].page_content})
print(result)


# print(docs[0].page_content)
# print(docs[0].metadata)