import time
from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader, PyPDFLoader

BASE_DIR = Path(__file__).parent
file_path = str(BASE_DIR / 'docs' / 'introduction-to-ai.pdf')

# PyMuPDFLoader: like PyPDFLoader, one Document per page, but faster and with richer metadata
start = time.perf_counter()
docs = PyMuPDFLoader(file_path).load()
mupdf_time = time.perf_counter() - start

print(len(docs))
print(docs[0].page_content[:500])
print(docs[0].metadata)   # includes author, creator, total_pages, format, ...

# Compare with PyPDFLoader on the same file
start = time.perf_counter()
pypdf_docs = PyPDFLoader(file_path).load()
pypdf_time = time.perf_counter() - start

print('\n--- PyMuPDF vs PyPDF ---')
print(f'PyMuPDF: {len(docs)} pages in {mupdf_time:.2f}s')
print(f'PyPDF  : {len(pypdf_docs)} pages in {pypdf_time:.2f}s')
print('PyMuPDF metadata keys:', sorted(docs[0].metadata))
print('PyPDF metadata keys  :', sorted(pypdf_docs[0].metadata))
