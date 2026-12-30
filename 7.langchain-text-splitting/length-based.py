from langchain_classic.text_splitter import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent

pdf_path = BASE_DIR / '6.langchain-document-loaders' / 'docs' / 'introduction-to-ai.pdf'

loader = PyPDFLoader(file_path=pdf_path)
docs = loader.load()

splitter = CharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=0,
    separator=''
)

result = splitter.split_documents(documents=docs)
print(result[0].page_content)