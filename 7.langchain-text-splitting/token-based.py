import tiktoken
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter, TokenTextSplitter

text = """
Space exploration has led to incredible scientific discoveries. From landing on the Moon to exploring Mars, humanity continues to push the boundaries of what's possible beyond our planet.

These missions have not only expanded our knowledge of the universe but have also contributed to advancements in technology here on Earth. Satellite communications, GPS, and even certain medical imaging techniques trace their roots back to innovations driven by space programs.
"""

# LLMs and embedding models count their limits in TOKENS, not characters.
# A token is roughly 4 characters of English text (about 3/4 of a word).
encoding = tiktoken.get_encoding("cl100k_base")   # tokenizer used by GPT-4 / text-embedding-3


def count_tokens(s: str) -> int:
    return len(encoding.encode(s))


print(f'Whole text: {len(text)} characters, {count_tokens(text)} tokens\n')

# 1. Character-based: chunk_size is measured in CHARACTERS
char_splitter = CharacterTextSplitter(chunk_size=100, chunk_overlap=0, separator=' ')
char_chunks = char_splitter.split_text(text)

print(f'--- CharacterTextSplitter (chunk_size=100 characters): {len(char_chunks)} chunks ---')
for chunk in char_chunks:
    print(f'[{len(chunk):3} chars | {count_tokens(chunk):2} tokens] {chunk}')

# 2. TokenTextSplitter: chunk_size is measured in TOKENS.
#    It cuts at exactly N tokens, so it can stop in the middle of a sentence.
token_splitter = TokenTextSplitter(encoding_name="cl100k_base", chunk_size=25, chunk_overlap=0)
token_chunks = token_splitter.split_text(text)

print(f'\n--- TokenTextSplitter (chunk_size=25 tokens): {len(token_chunks)} chunks ---')
for chunk in token_chunks:
    print(f'[{len(chunk):3} chars | {count_tokens(chunk):2} tokens] {chunk.strip()}')

# 3. Recursive + tiktoken (the usual choice): keeps paragraphs and sentences whole
#    like RecursiveCharacterTextSplitter, but measures chunk_size in tokens.
recursive_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base",
    chunk_size=25,
    chunk_overlap=0,
)
recursive_chunks = recursive_splitter.split_text(text)

print(f'\n--- RecursiveCharacterTextSplitter.from_tiktoken_encoder (chunk_size=25 tokens): {len(recursive_chunks)} chunks ---')
for chunk in recursive_chunks:
    print(f'[{len(chunk):3} chars | {count_tokens(chunk):2} tokens] {chunk}')
