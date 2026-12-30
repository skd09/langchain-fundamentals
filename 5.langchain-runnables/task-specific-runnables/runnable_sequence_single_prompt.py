from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence

prompt = PromptTemplate(
    template='Write a joke about {topic}',
    input_variables=['topic']
)

model = ChatOllama(model = "qwen3:4b-instruct", temperature=0.7) 

parser = StrOutputParser()

chain = RunnableSequence(prompt, model, parser)

result = chain.invoke({'topic': 'AI'})

print(result)