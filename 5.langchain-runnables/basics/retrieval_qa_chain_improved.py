from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_classic.chains.retrieval_qa.base import RetrievalQA

# Load the document
with open("docs.txt", "r", encoding="utf-8") as f:
    documents = [Document(page_content=f.read(), metadata={"source": "docs.txt"})]

# Split the text into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = text_splitter.split_documents(documents=documents)

# Convert text into embeddings & store in FAISS (Vector DB)
embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")
vector_store = InMemoryVectorStore.from_documents(documents=docs, embedding=embeddings)

# Create a retriever (this fetches the relevant document)
retriever = vector_store.as_retriever()

# Load the LLM
llm = OllamaLLM(model = "qwen3:4b-instruct", temperature=0.7) 

# Create RetrievalQAChain
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

# Ask a question
query = "How much time in minutes did engineers save per search, and why wasn't a cloud API used?"
answer = qa_chain.invoke(query)

print("Answer:", answer["result"])
