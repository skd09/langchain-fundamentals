from langchain_experimental.text_splitter import SemanticChunker
from langchain_ollama import OllamaEmbeddings

text = """
Farmers were working hard in the fields, preparing the soil and planting seeds for the next season. The sun was bright, and the air smelled of earth and fresh grass. The Indian Premier League (IPL) is the biggest cricket league in the world. People all over the world watch the matches and cheer for their favourite teams.

Terrorism is a big danger to peace and safety. It causes harm to people and creates fear in cities and villages. When such attacks happen, they leave behind pain and sadness. To fight terrorism, we need strong laws, alert security forces, and support from people who care about peace and safety.
"""

# SemanticChunker splits text by MEANING instead of by length:
#   1. Split the text into sentences
#   2. Embed every sentence
#   3. Measure the distance between each pair of neighbouring sentences
#   4. Start a new chunk wherever the distance is unusually large (the topic changes)
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

splitter = SemanticChunker(
    embeddings=embeddings,
    buffer_size=0,                           # compare single sentences (default 1 also mixes in neighbours)
    breakpoint_threshold_type="percentile",  # or "standard_deviation", "interquartile", "gradient"
    breakpoint_threshold_amount=80,          # split at the 20% largest jumps in meaning
)

result = splitter.split_text(text)

print(len(result), '\n')
for i, chunk in enumerate(result, start=1):
    print(f'--- Chunk {i} ---')
    print(chunk)
    print()
