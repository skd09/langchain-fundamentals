from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

model1 = ChatOllama(model = "qwen3:4b-instruct")
 # NOTE: Use a different model like ChatOpenAI() or ChatAnthropic(), if you have account
model2 = ChatOllama(model = "qwen3:4b-instruct")

parser = StrOutputParser()

prompt1 = PromptTemplate(
    template='Generate short and simple notes from the following text \n {text}',
    input_variables=['text']
)

prompt2 = PromptTemplate(
    template='Generate 5 short question answers from the following text \n {text}',
    input_variables=['text']
)

prompt3 = PromptTemplate(
    template='Merge the provided notes and quix into a single document \n  notes {notes} -> quiz {quiz}',
    input_variables=['notes', 'quiz']
)

parallel_chain = RunnableParallel({
    'notes': prompt1 | model1 | parser,
    'quiz': prompt2 | model2 | parser
})

merge_chain = prompt3 | model1 | parser

chain = parallel_chain | merge_chain

result = chain.invoke({'text':'AI'})

print(result)

chain.get_graph().print_ascii()