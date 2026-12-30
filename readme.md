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
```

Open the notebooks in `5.langchain-runnables/custom_runnable/` in Jupyter or VS Code and run the cells from top to bottom.

## Tech Stack

- **LangChain**: `langchain`, `langchain-core` (LCEL and Runnables), `langchain-community`, `langchain-text-splitters`, `langchain-classic` (legacy chains)
- **Vector stores**: FAISS (`faiss-cpu`), `InMemoryVectorStore`
- **Chain visualization**: `grandalf`
- **Providers**: OpenAI, Anthropic, Google Gemini, Hugging Face, Ollama
- **Embeddings and similarity**: `sentence-transformers`, `scikit-learn`, `numpy`
- **Validation**: `pydantic`
- **UI**: `streamlit`
- **Config**: `python-dotenv`
