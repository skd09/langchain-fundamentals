from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_classic.output_parsers.structured import StructuredOutputParser, ResponseSchema


model = ChatOllama(model = "qwen3:4b-instruct")

schama = [
    ResponseSchema(name='Fact 1', description='Fact 1 about the topic'),
    ResponseSchema(name='Fact 2', description='Fact 2 about the topic'),
    ResponseSchema(name='Fact 3', description='Fact 3 about the topic'),
]

parser = StructuredOutputParser.from_response_schemas(schama)

template = PromptTemplate(
    template='Give me 3 fact about{topic} /n {format_instruction}',
    input_variables=['topic'],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)

chain = template | model | parser

result = chain.invoke({'topic' : 'black hole'})

print(result)
print(type(result))