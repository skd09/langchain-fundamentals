from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS

# Load the document
loader = TextLoader('docs.txt')
documents = loader.load()

# Split the text into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = text_splitter.split_documents(documents=documents)

# Convert text into embeddings & store in FAISS
embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")
vector_store = FAISS.from_documents(docs, embeddings)

# Create a retriever (fetches relevant documents) -> Retrieval for Schematic Search
retriever = vector_store.as_retriever()

# Manually Retrieve Relevant Documents
query = "How much time in minutes did engineers save per search, and why wasn't a cloud API used?"
retrieved_docs = retriever.invoke(query)

# Combined Retrieved Text into a Single Prompt
retrieved_text = "\n".join([doc.page_content for doc in retrieved_docs])

# Initialize the LLM
llm = OllamaLLM(model = "qwen3:4b-instruct", temperature=0.7)

# Manually Pass Retrieved Text to LLM
prompt = (
    f"Based on the following text, write a 2-sentence executive summary "
    f"for a non-technical manager answering: {query}\n\n{retrieved_text}"
)
answer = llm.invoke(prompt)

# Print the Answer
print("Answer: ", answer)