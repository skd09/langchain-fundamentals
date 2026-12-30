from pathlib import Path
from langchain_community.document_loaders import UnstructuredMarkdownLoader

BASE_DIR = Path(__file__).parent
file_path = str(BASE_DIR / 'docs' / 'sample.md')

# mode='single' (default): the whole file becomes ONE Document
loader = UnstructuredMarkdownLoader(file_path)
docs = loader.load()

print('--- mode="single" ---')
print(len(docs))
print(docs[0].page_content)
print(docs[0].metadata)

# mode='elements': each heading, paragraph, list item, and table is its own Document,
# and metadata['category'] tells you what kind of element it is
loader = UnstructuredMarkdownLoader(file_path, mode='elements')
docs = loader.load()

print('\n--- mode="elements" ---')
print(len(docs))
for doc in docs:
    print(f"[{doc.metadata['category']}] {doc.page_content[:70]}")
