from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

markdown_text = """
# Smart Student Tracker

A simple Python-based project to manage and track student data, including grades, age, and academic status.

## Features

### Student Management

Add new students with their name, age, and grade. Update or remove existing students at any time.

### Reports

Check whether a student is passing, view class averages, and export a summary report as CSV. Reports can be filtered by grade range, age group, or enrolment year, and sorted by any column.

## Getting Started

Clone the repo, install Python 3.10+, and run the main script with `python main.py`.
"""

# Step 1: split at headings. Each chunk remembers which headings it sits under (in its metadata)
headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
    ("###", "Header 3"),
]

header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
header_docs = header_splitter.split_text(markdown_text)   # returns Document objects

print(f'--- Step 1: MarkdownHeaderTextSplitter -> {len(header_docs)} sections ---')
for doc in header_docs:
    print(doc.metadata)
    print(f'  ({len(doc.page_content)} chars) {doc.page_content}\n')

# Step 2: some sections may still be too long, so split those further by size.
# split_documents() keeps the header metadata on every smaller chunk.
size_splitter = RecursiveCharacterTextSplitter(
    chunk_size=120,
    chunk_overlap=0,
    separators=["\n\n", "\n", ". ", " ", ""],   # prefer to split between sentences
    keep_separator="end",                       # keep the ". " with its sentence
)
final_docs = size_splitter.split_documents(header_docs)

print(f'--- Step 2: + RecursiveCharacterTextSplitter (chunk_size=120) -> {len(final_docs)} chunks ---')
for doc in final_docs:
    print(doc.metadata)
    print(f'  ({len(doc.page_content)} chars) {doc.page_content}\n')
