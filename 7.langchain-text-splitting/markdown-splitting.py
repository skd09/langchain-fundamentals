from langchain_classic.text_splitter import RecursiveCharacterTextSplitter, Language


text = """
# Project Name: Smart Student Tracker

A simple Python-based project to manage and track student data, including their grades, age, and academic status.

## Features

- Add new students with relevant info
- View student details
- Check if a student is passing
- Easily extendable class-based design

## Tech Stack

- Python 3.10+
- No external dependencies

## Getting Started

1. Clone the repo
2. Run the main script with `python main.py`
"""

# from_language() uses Markdown-aware separators, so it splits on
# headings (#, ##, ###, ...), code blocks, and horizontal rules first, then lines and words
splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.MARKDOWN,
    chunk_size=200,
    chunk_overlap=0,
)

result = splitter.split_text(text=text)
print(len(result), '\n')

for i, chunk in enumerate(result, start=1):
    print(f'--- Chunk {i} ---')
    print(chunk)
    print()
