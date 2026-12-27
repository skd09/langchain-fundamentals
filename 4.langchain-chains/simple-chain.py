from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


model = ChatOllama(model = "qwen3:4b-instruct")

parser = StrOutputParser()

prompt = PromptTemplate(
    template='Generate 5 interesting facts about {topic}',
    input_variables=['topic']
)
chain = prompt | model | parser

result = chain.invoke({'topic' : 'AI'})

print(result)

chain.get_graph().print_ascii()