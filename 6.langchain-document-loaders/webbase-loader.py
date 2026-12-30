from langchain_community.document_loaders import WebBaseLoader
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

model = ChatOllama(model = "qwen3:4b-instruct")

prompt = PromptTemplate(
    template='Write a summary for the following - \n {topic}',
    input_variables=['topic']
)

parser = StrOutputParser()
model = ChatOllama(model = "qwen3:4b-instruct")

url = ' https://en.wikipedia.org/wiki/LangChain'
loader = WebBaseLoader(web_path=url)
docs = loader.load()

chain = prompt | model | parser

result = chain.invoke({'topic': docs[0].page_content})
print(result)


