from pathlib import Path
from langchain_community.document_loaders import Docx2txtLoader
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

BASE_DIR = Path(__file__).parent

# Docx2txtLoader reads the whole Word file into ONE Document (plain text, no formatting)
loader = Docx2txtLoader(str(BASE_DIR / 'docs' / 'sample.docx'))
docs = loader.load()

print(len(docs))
print(docs[0].page_content)
print(docs[0].metadata)

# Ask a question about the document
model = ChatOllama(model="qwen3:4b-instruct")

prompt = PromptTemplate(
    template='Answer the question using only this policy document.\n\n{policy}\n\nQuestion: {question}',
    input_variables=['policy', 'question'],
)

chain = prompt | model | StrOutputParser()

result = chain.invoke({
    'policy': docs[0].page_content,
    'question': 'How many days per week can I work remotely, and what equipment do I get?',
})

print('\n--- Answer ---')
print(result)
