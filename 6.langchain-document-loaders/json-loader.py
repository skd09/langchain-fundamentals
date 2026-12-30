from pathlib import Path
from langchain_community.document_loaders import JSONLoader

BASE_DIR = Path(__file__).parent
file_path = BASE_DIR / 'docs' / 'sample.json'

# 1. One Document per product, using only the "review" text as page_content
#    jq_schema picks out the data: '.products[]' = every item in the products list
loader = JSONLoader(
    file_path=file_path,
    jq_schema='.products[].review',
)
docs = loader.load()

print('--- Reviews only ---')
print(len(docs))
print(docs[0].page_content)
print(docs[0].metadata)   # {'source': ..., 'seq_num': 1}


# 2. Use one field as content and add other fields to the metadata
def add_metadata(record: dict, metadata: dict) -> dict:
    metadata['name'] = record.get('name')
    metadata['category'] = record.get('category')
    metadata['price'] = record.get('price')
    return metadata


loader = JSONLoader(
    file_path=file_path,
    jq_schema='.products[]',
    content_key='review',              # which field becomes page_content
    metadata_func=add_metadata,        # extra fields go into metadata
)
docs = loader.load()

print('\n--- Review + metadata ---')
for doc in docs:
    print(doc.metadata['name'], '|', doc.metadata['price'], '|', doc.page_content)


# 3. Keep the whole product object (as a JSON string) as page_content
loader = JSONLoader(
    file_path=file_path,
    jq_schema='.products[]',
    text_content=False,                # allow dicts, not just strings
)
docs = loader.load()

print('\n--- Whole object ---')
print(docs[0].page_content)
