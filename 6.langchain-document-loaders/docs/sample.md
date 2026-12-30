# Retrieval-Augmented Generation (RAG)

Retrieval-Augmented Generation combines a language model with a search step, so the model answers using **your own data** instead of only what it learned during training.

## Why use RAG?

- Reduces hallucinations by grounding answers in real documents
- Keeps answers up to date without retraining the model
- Lets you cite the source of each answer

## The RAG pipeline

1. **Load** documents with a document loader
2. **Split** them into smaller chunks
3. **Embed** each chunk into a vector
4. **Store** the vectors in a vector database
5. **Retrieve** the chunks most similar to the user's question
6. **Generate** an answer with the LLM using the retrieved chunks

## Common tools

| Step | Examples |
|------|----------|
| Loaders | TextLoader, PyPDFLoader, WebBaseLoader |
| Vector stores | FAISS, Chroma, Pinecone |
| Embeddings | OpenAI, Hugging Face, Ollama |

> Tip: chunk size and overlap have a big effect on answer quality. Start with 500 characters and a 50-character overlap.
