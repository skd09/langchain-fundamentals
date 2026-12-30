from langchain_text_splitters import RecursiveCharacterTextSplitter

text = (
    "The Eiffel Tower was completed in 1889 for the World's Fair in Paris. "
    "It was designed by the engineering company of Gustave Eiffel. "
    "At first, many artists criticised its design. "
    "Today it is one of the most visited monuments in the world."
)


def show(chunk_overlap: int) -> None:
    splitter = RecursiveCharacterTextSplitter(chunk_size=60, chunk_overlap=chunk_overlap)
    chunks = splitter.split_text(text)

    print(f'--- chunk_overlap={chunk_overlap}: {len(chunks)} chunks ---')
    for i, chunk in enumerate(chunks, start=1):
        print(f'{i}. {chunk}')
    print()


# No overlap: chunks end abruptly. Chunk 2 starts with "in Paris", and chunk 3
# starts with "Gustave Eiffel", so each chunk loses the context of the one before it.
show(chunk_overlap=0)

# With overlap: up to 20 characters from the end of each chunk are repeated
# at the start of the next one, so context carries across chunk boundaries.
# The cost: more chunks, and some text is stored (and embedded) twice.
show(chunk_overlap=20)
