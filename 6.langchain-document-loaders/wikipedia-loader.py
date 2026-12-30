from langchain_community.document_loaders import WikipediaLoader

# WikipediaLoader searches Wikipedia and returns one Document per matching article
loader = WikipediaLoader(
    query='LangChain',
    load_max_docs=2,          # how many articles to fetch
    doc_content_chars_max=2000,  # trim each article's text
)
docs = loader.load()

print(len(docs))
for doc in docs:
    print('\nTitle  :', doc.metadata['title'])
    print('Source :', doc.metadata['source'])
    print('Summary:', doc.metadata['summary'][:200], '...')

print('\n--- First article content ---')
print(docs[0].page_content[:800])
