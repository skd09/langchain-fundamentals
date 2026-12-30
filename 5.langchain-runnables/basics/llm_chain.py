from langchain_ollama import OllamaLLM
from langchain_classic.chains.llm import LLMChain
from langchain_core.prompts import PromptTemplate

# Load the LLM
llm = OllamaLLM(model = "qwen3:4b-instruct", temperature=0.7) 

# Create a Prompt Template
prompt = PromptTemplate(
    input_variables=["topic"], # Defines what input is needed 
    template="Suggest a catchy blog title about {topic}."
)

# Create an LLMChain
chain = LLMChain(llm=llm, prompt=prompt)

# Ruh the chain with a specific topic
topic = input('Enter a topic: ')
output = chain.invoke({'topic': topic})

print("Generated Blog Title:", output)
