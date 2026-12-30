# LangChain Fundamentals

Small, self-contained Python scripts I wrote while learning [LangChain](https://python.langchain.com/). Each folder covers one core concept, and the numbered files build on each other.

## Topics

| # | Folder | What it covers |
|---|--------|----------------|
| 1 | [`1.langchain-models`](1.langchain-models) | LLMs, chat models, and embedding models from several providers |
| 2 | [`2.langchain-prompts`](2.langchain-prompts) | Prompt templates, chat messages, chat history, and a Streamlit UI |
| 3 | [`3.langchain-outputs`](3.langchain-outputs) | Structured output (TypedDict, Pydantic, JSON Schema) and output parsers |
| 4 | [`4.langchain-chains`](4.langchain-chains) | Simple, sequential, parallel, and conditional chains built with LCEL |
| 5 | [`5.langchain-runnables`](5.langchain-runnables) | Why Runnables exist, a Runnable built from scratch, and LangChain's built-in Runnables |
| 6 | [`6.langchain-document-loaders`](6.langchain-document-loaders) | Loading text, PDF, CSV, JSON, Word, Markdown, web pages, Wikipedia, and whole directories into `Document` objects; `load()` vs `lazy_load()` |
| 7 | [`7.langchain-text-splitting`](7.langchain-text-splitting) | Length, token, text-structure, document-structure (code, Markdown, headers), and semantic splitting; chunk overlap |

### 1. Models — `1.langchain-models/`

**`1.llms/`**
- `1_llm_demo.py`: a plain text-completion LLM (`OpenAI`, `gpt-3.5-turbo-instruct`)

**`2.chat-models/`**: the same question sent to different providers
- `1_chatmodel_openai.py`: `ChatOpenAI` (GPT-4o) with `temperature` and `max_completion_tokens`
- `2_chatmodel_anthropic.py`: `ChatAnthropic` (Claude)
- `3_chatmodel_google.py`: `ChatGoogleGenerativeAI` (Gemini)
- `4_chatmodel_hf_api.py`: Hugging Face Inference API via `HuggingFaceEndpoint`
- `5_chatmodel_hf_local.py`: a Hugging Face model run locally with `HuggingFacePipeline`
- `6_chatmodel_hf_ollama.py`: a local model through Ollama (`ChatOllama`)

**`3.embedded-models/`**
- `1_embedding_openai_query.py`: embed a single query with `OpenAIEmbeddings`
- `2_embedding_openai_docs copy.py`: embed a list of documents
- `3_embedding_hf_local.py`: local embeddings with `sentence-transformers/all-MiniLM-L6-v2`
- `4_document_similarity.py`: semantic search, finding the document closest to a query with cosine similarity (OpenAI)
- `5_document_similarity_local.py`: the same search using local Hugging Face embeddings

### 2. Prompts — `2.langchain-prompts/`

- `prompt_generator.py`: builds a research-paper summary `PromptTemplate` and saves it to `template.json`
- `prompt_template.py`: a Streamlit "Research Tool" that loads `template.json` with `load_prompt` and runs `template | model` as a chain
- `prompt_ui.py`: a minimal Streamlit prompt UI (work in progress)
- `messages.py`: `SystemMessage`, `HumanMessage`, and `AIMessage`
- `chatbot.py`: a terminal chatbot that keeps the conversation history (type `exit` to quit)
- `chat_prompt_template.py`: `ChatPromptTemplate` with variables in the system and human messages
- `message_placeholder.py`: `MessagesPlaceholder` for adding past chat history (from `chat_history.txt`) to a prompt

### 3. Outputs — `3.langchain-outputs/`

#### 3.1 Structured output — `1.structured/`

- `typeddict_demo.py`: `TypedDict` basics
- `pydantic_demo.py`: Pydantic models with validation, defaults, `EmailStr`, and type coercion
- `json_schema.json`: an example JSON Schema
- `with_structured_output_typeddict.py`: pull structured data out of a product review using a `TypedDict` schema
- `with_structured_output_pydantic.py`: the same task with a Pydantic schema
- `with_structured_output_json.py`: the same task with a raw JSON Schema

#### When to use what

| Feature | TypedDict | Pydantic | JSON Schema |
|---------|:---------:|:--------:|:-----------:|
| Basic structure | ✅ | ✅ | ✅ |
| Type enforcement | ✅ | ✅ | ✅ |
| Data validation | ❌ | ✅ | ✅ |
| Default values | ❌ | ✅ | ❌ |
| Automatic conversion | ❌ | ✅ | ❌ |
| Cross-language compatibility | ❌ | ❌ | ✅ |

- **TypedDict**: you only need type hints for structure and don't need validation.
- **Pydantic**: you need validation, default values, or automatic type conversion (for example, `'31'` becoming `31`).
- **JSON Schema**: the schema has to work across languages, or you don't want Python-specific dependencies.

> **Note: how `with_structured_output` works**
>
> `with_structured_output` gets structured data from the model in one of two ways, chosen with the `method` argument:
>
> - **`function_calling`**: the schema is sent as a tool or function definition, and the model replies with a tool call whose arguments match it. This is the usual choice for OpenAI models, and Claude also relies on tool calling.
> - **`json_mode`**: the model is told to reply with plain JSON, which is then parsed. This suits models that support a JSON output mode, such as Gemini and many local models.
>
> ```python
> structured_model = model.with_structured_output(Review, method="json_mode")
> ```
>
> Newer OpenAI integrations also support `method="json_schema"` (native structured outputs). Not every model supports every method, so check your provider's integration docs.

#### 3.2 Output parsers — `2.output-parsers/`

Output parsers turn a model's raw text reply into a usable format, such as a string, a dict or a Pydantic object. Unlike `with_structured_output`, they work with **any** model, including ones without native structured output or function calling (for example, small local models in Ollama). Parsers are Runnables, so they slot straight into a chain: `prompt | model | parser`.

- `str-output-parser1.py`: the problem that `StrOutputParser` solves. Two prompts are chained by hand: a detailed report, then a 5-point summary, with `.content` pulled out of the first reply manually.
- `str-output-parser.py`: the same two-step flow as a single chain, `template1 | model | parser | template2 | model | parser`
- `json-output-parser.py`: `JsonOutputParser` returns a Python `dict`. The format instructions from `parser.get_format_instructions()` are added to the prompt through `partial_variables`.
- `structured-output-parser.py`: `StructuredOutputParser` with a list of `ResponseSchema` objects, so the JSON has the keys you define
- `pydantic-output-parser.py`: `PydanticOutputParser` returns a validated Pydantic object (here, a `Person` with the rule `age > 18`)

| Parser | Returns | Enforces a schema? | Validates data? |
|--------|---------|:------------------:|:---------------:|
| `StrOutputParser` | `str` | ❌ | ❌ |
| `JsonOutputParser` | `dict` | ❌ (any JSON) | ❌ |
| `StructuredOutputParser` | `dict` | ✅ (keys) | ❌ |
| `PydanticOutputParser` | Pydantic model | ✅ | ✅ |

> **Note:** `StructuredOutputParser` and `ResponseSchema` are legacy classes that now live in the `langchain-classic` package (`from langchain_classic.output_parsers.structured import ...`). For new code, prefer `PydanticOutputParser` or `with_structured_output`.

### 4. Chains — `4.langchain-chains/`

A chain connects steps (prompt → model → parser → …) so that the output of one step becomes the input of the next. The chains here are built with **LCEL** (LangChain Expression Language) and the `|` pipe operator. Every component is a *Runnable*, so a whole chain runs with a single `.invoke()`.

- `simple-chain.py`: **simple chain**, a single `prompt | model | parser` that generates 5 facts about a topic
- `sequential-chain.py`: **sequential chain**, where one model's output feeds the next prompt: a detailed report, then a 5-point summary of it
- `parallel-chain.py`: **parallel chain**. `RunnableParallel` runs two branches on the same input at once (notes and a quiz, possibly on different models), then a final chain merges them into one document.
- `conditional-chain.py`: **conditional chain**. A classifier uses `PydanticOutputParser` to label the feedback's sentiment, then `RunnableBranch` picks the matching response chain. A `RunnableLambda` serves as the default branch.

```text
Simple:       prompt → model → parser

Sequential:   prompt1 → model → parser → prompt2 → model → parser

Parallel:            ┌→ notes chain ─┐
              input ─┤               ├→ merge chain → result
                     └→ quiz chain  ─┘

Conditional:  classifier ─→ positive? → positive-response chain
                         ├→ negative? → negative-response chain
                         └→ otherwise → default (RunnableLambda)
```

**Key building blocks** (from `langchain_core.runnables`):

| Runnable | Purpose |
|----------|---------|
| `RunnableParallel` | Runs several runnables on the same input and returns a dict of their results |
| `RunnableBranch` | Takes a list of `(condition, runnable)` pairs and runs the first one whose condition is true, otherwise a default |
| `RunnableLambda` | Wraps a plain Python function so it can be used in a chain |

> **Tip:** every script ends with `chain.get_graph().print_ascii()`, which prints the chain's structure in the terminal. It needs the `grandalf` package, which is already in `requirements.txt`.

### 5. Runnables — `5.langchain-runnables/`

A **Runnable** is LangChain's standard unit of work. Prompts, models, parsers, retrievers, and chains all share the same interface (`invoke`, `batch`, `stream`), so any Runnable can be connected to any other. This folder shows the problem Runnables solve, builds one from scratch, and then uses LangChain's built-in Runnables.

#### 5.1 The problem — `basics/`

Before Runnables, every component had its own method (`format`, `predict`, `run`, `get_relevant_documents`, …), and LangChain shipped a separate, hard-wired chain class for each use case. These scripts show that "old way":

- `simple_llm_app.py` / `runnable_demo.py`: format a prompt by hand with `prompt.format()`, then call the LLM
- `llm_chain.py`: the legacy `LLMChain` class (from `langchain-classic`) that joins a prompt and an LLM
- `pdf_reader.py`: a manual RAG pipeline: load `docs.txt` → split into chunks → embed with `OllamaEmbeddings` → store in **FAISS** → retrieve → build the prompt by hand → ask the LLM
- `retrieval_qa_chain.py`: the same pipeline using the legacy `RetrievalQA` chain
- `retrieval_qa_chain_improved.py`: `RetrievalQA` with an `InMemoryVectorStore` instead of FAISS, so there's no extra dependency
- `docs.txt`: a sample document (a fictional project report) used by the RAG scripts

#### 5.2 Building a Runnable from scratch — `custom_runnable/`

Two notebooks rebuild LangChain's core idea in plain Python, with fake components:

- `langchain_chains.ipynb`: a `FakeLLM`, `FakePromptTemplate`, and `FakeLLMChain`. Each class has its own method name (`predict`, `format`, `run`), so they don't fit together easily.
- `langchain_chains_with_runnable.ipynb`: the fix. An abstract `Runnable` base class makes every component implement `invoke()`. A `RunnableConnector` then runs a list of Runnables in order, passing each output to the next step. Because the connector is itself a Runnable, chains can be nested inside other chains (`final_chain = RunnableConnector([chain1, chain2])`).

```python
class Runnable(ABC):
    @abstractmethod
    def invoke(self, input_data): ...

class RunnableConnector(Runnable):
    def invoke(self, input_data):
        for runnable in self.runnable_list:
            input_data = runnable.invoke(input_data)   # output of one → input of next
        return input_data
```

#### 5.3 Built-in Runnables — `task-specific-runnables/`

LangChain's own Runnables (from `langchain_core.runnables`) for joining components:

- `runnable_sequence_single_prompt.py`: `RunnableSequence(prompt, model, parser)`, which runs steps in order
- `runnable_sequence_multi_prompt.py`: a longer sequence: write a joke, then explain it
- `runnable_parallel.py`: `RunnableParallel` writes a tweet and a LinkedIn post from the same topic at once
- `runnable_pass_through.py`: `RunnablePassthrough` returns its input unchanged, so the original joke is kept next to its explanation
- `runnable_lambda.py`: `RunnableLambda` turns a Python function (a word counter) into a Runnable
- `runnable_branch.py`: `RunnableBranch` summarizes the report only if it's longer than 500 words, and otherwise passes it through
- `LCEL.py`: the same as `RunnableSequence`, written with the `|` operator: `prompt | model | parser`

| Runnable | What it does | Example |
|----------|--------------|---------|
| `RunnableSequence` | Runs steps one after another | `RunnableSequence(prompt, model, parser)` |
| `RunnableParallel` | Runs several steps on the same input and returns a dict | `RunnableParallel({'a': chain1, 'b': chain2})` |
| `RunnablePassthrough` | Returns its input unchanged | Keeps the original value next to processed ones |
| `RunnableLambda` | Wraps a Python function | `RunnableLambda(lambda x: len(x.split()))` |
| `RunnableBranch` | Runs the first branch whose condition is true | `RunnableBranch((cond, chain), default)` |

> **LCEL:** `prompt | model | parser` is shorthand for `RunnableSequence(prompt, model, parser)`. The `|` operator works because every component is a Runnable.

**Task-specific vs. primitive Runnables**

- **Task-specific Runnables** are LangChain's core components with a specific job: `PromptTemplate`, `ChatOllama`, `StrOutputParser`, retrievers, and so on.
- **Runnable primitives** are the building blocks that connect them: `RunnableSequence`, `RunnableParallel`, `RunnablePassthrough`, `RunnableLambda`, and `RunnableBranch`.

### 6. Document Loaders — `6.langchain-document-loaders/`

Document loaders read data from a source (a text file, PDF, CSV, web page, …) and turn it into a list of LangChain `Document` objects. Each `Document` has:

- `page_content`: the text
- `metadata`: information about where the text came from, such as the source file and page number

Loaders are the first step of a RAG pipeline: **load → split → embed → store → retrieve**.

#### Core loaders

- `text-loader.py`: `TextLoader` reads `docs/doc.txt` into a single `Document`, then a `prompt | model | parser` chain summarizes it. The file path is built from the script's own folder (`Path(__file__).parent`), so the script works from any directory.
- `py-pdf-loader.py`: `PyPDFLoader` reads `docs/introduction-to-ai.pdf` and returns **one `Document` per page**. The script prints the page count, content, and metadata.
- `csv-loader.py`: `CSVLoader` reads `docs/sample.csv` and returns **one `Document` per row**, with `page_content` written as `column: value` lines and the row number in `metadata`
- `webbase-loader.py`: `WebBaseLoader(web_path=url)` fetches a web page (the Wikipedia article on LangChain), and a chain summarizes it
- `directory-loader.py`: `DirectoryLoader` loads every file in a folder that matches a glob pattern (here, all PDFs in `docs/`), using `loader_cls=PyPDFLoader` for each file
- `directory-loader-lazy.py`: the same loader using `lazy_load()`, which loops over a generator instead of building a list
- `merge-data-loader.py`: loads **different file types** from one folder by using one `DirectoryLoader` per type (PDF and TXT) and joining the results

#### More loaders worth knowing

| Script | Loader | Loads | Output |
|--------|--------|-------|--------|
| `json-loader.py` | `JSONLoader` | `docs/sample.json` | One `Document` per item picked by `jq_schema`. Shown three ways: one field only, a field plus metadata (`content_key` + `metadata_func`), and the whole object (`text_content=False`). |
| `docx-loader.py` | `Docx2txtLoader` | `docs/sample.docx` | The whole Word file as **one** plain-text `Document`, then a chain answers a question about the policy |
| `markdown-loader.py` | `UnstructuredMarkdownLoader` | `docs/sample.md` | `mode='single'` gives one `Document`. `mode='elements'` gives one per heading, paragraph, list item, or table, labelled in `metadata['category']`. |
| `pymupdf-loader.py` | `PyMuPDFLoader` | `docs/introduction-to-ai.pdf` | One `Document` per page. The script also times it against `PyPDFLoader`: PyMuPDF is about 2× faster and returns more metadata. |
| `wikipedia-loader.py` | `WikipediaLoader` | Wikipedia search results | One `Document` per article, with `title`, `source` URL, and `summary` in the metadata (needs internet) |

#### Sample files — `docs/`

| File | Contents | Used by |
|------|----------|---------|
| `doc.txt` | A poem | `text-loader.py`, `merge-data-loader.py` |
| `introduction-to-ai.pdf` | A 44-page AI guide | PDF, directory, and merge loaders |
| `sample.csv` | 15 fictional employees | `csv-loader.py` |
| `sample.json` | 5 fictional products with reviews | `json-loader.py` |
| `sample.docx` | A fictional remote work policy | `docx-loader.py` |
| `sample.md` | A short RAG explainer with headings, lists, and a table | `markdown-loader.py` |

```python
from langchain_community.document_loaders import PyPDFLoader

docs = PyPDFLoader('docs/introduction-to-ai.pdf').load()
print(len(docs))            # number of pages
print(docs[0].page_content) # text of page 1
print(docs[0].metadata)     # e.g. {'source': ..., 'page': 0, ...}
```

#### Choosing a PDF loader

| Use case | Recommended loader |
|----------|--------------------|
| Simple, clean PDFs | `PyPDFLoader` |
| PDFs with tables or columns | `PDFPlumberLoader` |
| Scanned or image PDFs | `UnstructuredPDFLoader` or `AmazonTextractPDFLoader` |
| Layout and image data needed | `PyMuPDFLoader` |
| Best structure extraction | `UnstructuredPDFLoader` |

> **Note:** each loader needs its own package. `PyPDFLoader` uses `pypdf` (already in `requirements.txt`). The others need `pdfplumber`, `pymupdf`, `unstructured`, or `boto3` (for Amazon Textract).

#### DirectoryLoader and glob patterns

`DirectoryLoader` loads many files from a directory (folder) at once. The `glob` argument chooses which files to load, and `loader_cls` chooses the loader used for each file.

```python
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

loader = DirectoryLoader(
    path='docs',
    glob='*.pdf',
    loader_cls=PyPDFLoader
)
```

| Glob pattern | What it loads |
|--------------|---------------|
| `"**/*.txt"` | All `.txt` files in all subfolders |
| `"*.pdf"` | All `.pdf` files in the root directory |
| `"data/*.csv"` | All `.csv` files in the `data/` folder |
| `"**/*"` | All files (any type, all folders) |

`**` means a recursive search through subfolders.

#### `load()` vs `lazy_load()`

| | `load()` | `lazy_load()` |
|--|----------|---------------|
| **Loading style** | Eager loading: everything at once | Lazy loading: on demand |
| **Returns** | A **list** of `Document` objects | A **generator** of `Document` objects |
| **Memory** | Loads all documents into memory immediately | Fetches documents one at a time, as needed |
| **Best when** | There are few documents, or you want everything loaded upfront | You have large documents or lots of files, or want to stream processing (such as chunking and embedding) without using much memory |

```python
# Eager: a list, so len() and indexing work
docs = loader.load()
print(len(docs), docs[0].metadata)

# Lazy: a generator, so loop over it
for doc in loader.lazy_load():
    print(doc.metadata)
```

> **Note:** a generator has no `len()` and can't be indexed (`docs[0]`). Use `load()` for that, or wrap the generator in `list(...)`, which loads everything and loses the memory benefit.

#### Loading several file types from one folder

A single `DirectoryLoader` uses only one `loader_cls`. To load mixed formats, create one loader per file type and combine their results:

```python
pdf_loader = DirectoryLoader('docs', glob='**/*.pdf', loader_cls=PyPDFLoader)
txt_loader = DirectoryLoader('docs', glob='**/*.txt', loader_cls=TextLoader,
                             loader_kwargs={'encoding': 'utf-8'})

# Option 1: join the lists
docs = pdf_loader.load() + txt_loader.load()

# Option 2: MergedDataLoader, which also supports lazy_load()
from langchain_community.document_loaders.merge import MergedDataLoader
loader = MergedDataLoader(loaders=[pdf_loader, txt_loader])
for doc in loader.lazy_load():
    print(doc.metadata['source'])
```

`loader_kwargs` passes arguments (such as `encoding`) to the loader used for each file.

### 7. Text Splitting — `7.langchain-text-splitting/`

Text splitters break large documents into smaller **chunks**. This is the step after loading in a RAG pipeline (**load → split → embed → store → retrieve**). Splitting matters because:

- LLMs and embedding models have **context limits**, so a whole book won't fit
- Smaller, focused chunks give **better embeddings and more precise retrieval**
- Sending only the relevant chunks to the model **saves tokens**

#### Scripts

| Script | Splitter | How it splits |
|--------|----------|---------------|
| `length-based.py` | `CharacterTextSplitter` | Loads the 44-page PDF from section 6 and cuts it into 100-character chunks with `split_documents()` (1,014 chunks). `separator=''` cuts at exactly 100 characters, even mid-word. |
| `text-structure-based.py` | `CharacterTextSplitter` | The same length-based split on a plain string with `split_text()`, to show how sentences and words get cut in half |
| `document-structure-based.py` | `RecursiveCharacterTextSplitter` | Splits at the most natural boundary that still fits `chunk_size`: paragraphs (`\n\n`) first, then lines (`\n`), then words (`" "`), then characters. Sentences stay whole. |
| `python-code-splitting.py` | `RecursiveCharacterTextSplitter.from_language(Language.PYTHON)` | Splits code at `class` and `def` boundaries first, so functions aren't cut in half |
| `markdown-splitting.py` | `RecursiveCharacterTextSplitter.from_language(Language.MARKDOWN)` | Splits at headings (`#`, `##`, …), code blocks, and horizontal rules first, so each chunk starts at a section |
| `semantic-meaning-based.py` | `SemanticChunker` (from `langchain-experimental`) | Splits where the **meaning changes**, using embeddings. See below. |
| `token-based.py` | `TokenTextSplitter`, `RecursiveCharacterTextSplitter.from_tiktoken_encoder` | Measures `chunk_size` in **tokens** instead of characters. See below. |
| `markdown-header-splitting.py` | `MarkdownHeaderTextSplitter` + `RecursiveCharacterTextSplitter` | Splits at headings, records them in each chunk's metadata, then splits long sections by size. See below. |
| `chunk-overlap.py` | `RecursiveCharacterTextSplitter` | The same text with `chunk_overlap=0` and `chunk_overlap=20`, to show what overlap does. See below. |

#### The four types of text splitting

| Type | Splits by | Splitter | Strength | Weakness |
|------|-----------|----------|----------|----------|
| **Length-based** | A fixed number of characters or tokens | `CharacterTextSplitter`, `TokenTextSplitter` | Simple and fast, with predictable chunk sizes | Ignores grammar and meaning, so words and sentences get cut |
| **Text-structure-based** | Paragraphs → lines → words → characters | `RecursiveCharacterTextSplitter` | Keeps paragraphs and sentences whole. A good default for most text. | Still unaware of meaning |
| **Document-structure-based** | The format's own structure (code, Markdown, HTML, …) | `from_language(Language.X)` | Respects functions, classes, and headings | Only for structured formats |
| **Semantic-meaning-based** | Changes in topic, found with embeddings | `SemanticChunker` | Each chunk covers one idea | Slower, needs an embedding model, and results depend on the model and threshold |

> **Tip:** `RecursiveCharacterTextSplitter` is the usual default. `from_language()` supports about 25 formats, including `PYTHON`, `MARKDOWN`, `JS`, `TS`, `JAVA`, `GO`, `HTML`, and `LATEX`.

#### Semantic chunking — `semantic-meaning-based.py`

The other splitters only look at length or formatting. A paragraph that switches topic halfway through stays in one chunk if it fits the size limit. `SemanticChunker` splits by **meaning** instead:

1. Split the text into sentences
2. Turn each sentence into an embedding (a vector)
3. Measure the distance between each pair of neighbouring sentences
4. Start a new chunk wherever the distance is unusually large, which means the topic changed

```python
from langchain_experimental.text_splitter import SemanticChunker
from langchain_ollama import OllamaEmbeddings

splitter = SemanticChunker(
    embeddings=OllamaEmbeddings(model="mxbai-embed-large"),
    buffer_size=0,
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=80,
)
chunks = splitter.split_text(text)
```

The sample text mixes three unrelated topics (farming, the IPL, and terrorism), and the first two share one paragraph. A length-based splitter can't separate them, but `SemanticChunker` returns exactly **one chunk per topic**:

```
--- Chunk 1 ---  Farmers were working hard in the fields ... smelled of earth and fresh grass.
--- Chunk 2 ---  The Indian Premier League (IPL) is the biggest cricket league ...
--- Chunk 3 ---  Terrorism is a big danger to peace and safety ...
```

**Key parameters**

| Parameter | What it does |
|-----------|--------------|
| `embeddings` | The embedding model that measures meaning. Results vary a lot between models. |
| `breakpoint_threshold_type` | How a "big jump" is defined: `percentile` (default), `standard_deviation`, `interquartile`, or `gradient` |
| `breakpoint_threshold_amount` | The cutoff for that type, such as `80` for percentile or `1` for standard deviation. A **lower value gives more, smaller chunks.** |
| `buffer_size` | How many neighbouring sentences are combined with each sentence before embedding. The default is `1`, which smooths results but can move boundaries by a sentence. `0` compares single sentences. |

> **Note:** semantic chunking is sensitive to the model and threshold. With `qwen3-embedding:0.6b` and the default `buffer_size=1`, the farming/IPL boundary landed one sentence too early. `mxbai-embed-large` with `buffer_size=0` split the topics correctly. Try a few settings on your own data.

#### Token-based splitting — `token-based.py`

LLMs and embedding models count their limits in **tokens**, not characters. A token is roughly 4 characters of English, or about ¾ of a word. Measuring chunks in tokens guarantees they fit the model's limit.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter, TokenTextSplitter

# Cuts at exactly N tokens, even mid-sentence
TokenTextSplitter(encoding_name="cl100k_base", chunk_size=25, chunk_overlap=0)

# The usual choice: keeps paragraphs and sentences whole, but counts tokens
RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base", chunk_size=25, chunk_overlap=0
)
```

On the sample text (468 characters, 78 tokens):

| Splitter | Chunks | What happens |
|----------|:------:|--------------|
| `CharacterTextSplitter` (100 characters) | 5 | Chunks hold 15–17 tokens each. The token count varies with the words used. |
| `TokenTextSplitter` (25 tokens) | 4 | Exactly 25 tokens per chunk. It cuts mid-sentence and leaves a 3-token scrap ("space programs."). |
| `from_tiktoken_encoder` (25 tokens) | 4 | Up to 25 tokens per chunk, and the first paragraph's ending stays together as its own chunk |

> **Note:** `cl100k_base` is the tokenizer used by GPT-4 and OpenAI's embedding models (it needs `tiktoken`). For Hugging Face or Ollama models, use `from_huggingface_tokenizer()` with that model's tokenizer for exact counts. `cl100k_base` is still a good estimate.

#### Markdown header splitting — `markdown-header-splitting.py`

`MarkdownHeaderTextSplitter` splits at every heading and stores the headings in each chunk's **metadata**, so you always know which section a chunk came from. That's useful for citing sources and for filtering during retrieval.

```python
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

header_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "Header 1"), ("##", "Header 2"), ("###", "Header 3")]
)
sections = header_splitter.split_text(markdown_text)        # list of Document objects

# Chain a second splitter for sections that are still too long.
# split_documents() keeps the header metadata on every smaller chunk.
size_splitter = RecursiveCharacterTextSplitter(chunk_size=120, chunk_overlap=0)
chunks = size_splitter.split_documents(sections)
```

Result: 4 sections become 5 chunks. Only the long "Reports" section is split again, and both of its chunks keep the full heading path:

```
{'Header 1': 'Smart Student Tracker', 'Header 2': 'Features', 'Header 3': 'Reports'}
  Check whether a student is passing, view class averages, and export a summary report as CSV.
{'Header 1': 'Smart Student Tracker', 'Header 2': 'Features', 'Header 3': 'Reports'}
  Reports can be filtered by grade range, age group, or enrolment year, and sorted by any column.
```

> **`from_language(Language.MARKDOWN)` vs `MarkdownHeaderTextSplitter`:** the first one splits *near* headings to fit a size and returns plain strings. The second splits *at every* heading and records the headings as metadata. Chaining it with a size-based splitter gives you both.

#### Chunk overlap — `chunk-overlap.py`

`chunk_overlap` repeats the end of each chunk at the start of the next one, so context isn't lost at a boundary.

```
chunk_overlap=0  → 5 chunks
1. The Eiffel Tower was completed in 1889 for the World's Fair
2. in Paris. It was designed by the engineering company of
3. Gustave Eiffel. At first, many artists criticised its
...

chunk_overlap=20 → 6 chunks
1. The Eiffel Tower was completed in 1889 for the World's Fair
2. the World's Fair in Paris. It was designed by the
3. was designed by the engineering company of Gustave Eiffel.
...
```

Without overlap, chunk 2 begins with "in Paris", cut off from the sentence it belongs to. With overlap, "the World's Fair" is repeated, so the chunk makes sense on its own. The cost is more chunks, and some text is stored and embedded twice.

> **Note:** overlap is measured in characters (or tokens) but only whole pieces are repeated. If your pieces are long sentences and the overlap is smaller than a sentence, nothing gets repeated. Overlap shows up when the overlap is larger than the pieces being joined (here, words).

#### Key concepts

- **`chunk_size`**: the maximum size of each chunk, in characters by default
- **`chunk_overlap`**: text repeated between neighbouring chunks, so context isn't lost at a boundary. Around 10–20% of `chunk_size` is a common start (for example, 500 and 50).
- **`split_text()`**: string in, list of strings out
- **`split_documents()`**: `Document` objects in, `Document` objects out, with metadata kept
- **`create_documents()`**: strings in, `Document` objects out
- **Chunk size trade-off**: small chunks give precise retrieval but little context. Large chunks give more context, but retrieval is noisier and uses more tokens.

## Setup

### 1. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

### 2. Install the dependencies

```bash
pip install -r requirements.txt
pip install streamlit            # needed for the Streamlit apps in 2.langchain-prompts
```

### 3. Add your API keys

Copy the example file and fill in the keys for the providers you plan to use:

```bash
cp .env.example .env
```

```env
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
GOOGLE_GENAI_API_KEY=...
HUGGINGFACEHUB_API_TOKEN=...
```

`.env` holds secrets, so keep it out of git.

### 4. (Optional) Set up Ollama for local models

Most of the prompt and output examples use a local model through [Ollama](https://ollama.com/), so they need no API key:

```bash
ollama pull qwen3:4b-instruct
ollama pull qwen3-embedding:0.6b     # embedding model for the RAG scripts in 5.langchain-runnables/basics
ollama pull mxbai-embed-large        # embedding model for semantic chunking in 7.langchain-text-splitting
```

## Running the examples

Run a script from inside its own folder. Some scripts read files with relative paths, such as `template.json`, `chat_history.txt`, and `docs.txt`.

```bash
cd 1.langchain-models/2.chat-models
python 1_chatmodel_openai.py

cd 2.langchain-prompts
python prompt_generator.py           # creates template.json
streamlit run prompt_template.py     # opens the Research Tool in your browser

cd 3.langchain-outputs/1.structured
python with_structured_output_pydantic.py

cd 3.langchain-outputs/2.output-parsers
python pydantic-output-parser.py

cd 4.langchain-chains
python parallel-chain.py

cd 5.langchain-runnables/basics
python pdf_reader.py

cd 5.langchain-runnables/task-specific-runnables
python runnable_branch.py

cd 6.langchain-document-loaders
python py-pdf-loader.py
python json-loader.py
python wikipedia-loader.py           # needs internet

cd 7.langchain-text-splitting
python document-structure-based.py
python semantic-meaning-based.py     # needs: ollama pull mxbai-embed-large
```

Open the notebooks in `5.langchain-runnables/custom_runnable/` in Jupyter or VS Code and run the cells from top to bottom.

## Tech Stack

- **LangChain**: `langchain`, `langchain-core` (LCEL and Runnables), `langchain-community`, `langchain-text-splitters`, `langchain-classic` (legacy chains)
- **Vector stores**: FAISS (`faiss-cpu`), `InMemoryVectorStore`
- **Text splitting**: `langchain-text-splitters`, `langchain-experimental` (`SemanticChunker`), `tiktoken` (token counting)
- **Document loading**: `langchain-community` loaders, `pypdf`, `pymupdf`, `beautifulsoup4`, `jq`, `docx2txt`, `unstructured`, `markdown`, `wikipedia`
- **Chain visualization**: `grandalf`
- **Providers**: OpenAI, Anthropic, Google Gemini, Hugging Face, Ollama
- **Embeddings and similarity**: `sentence-transformers`, `scikit-learn`, `numpy`
- **Validation**: `pydantic`
- **UI**: `streamlit`
- **Config**: `python-dotenv`
