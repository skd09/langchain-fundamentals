# LangChain Fundamentals

Small, self-contained Python scripts I wrote while learning [LangChain](https://python.langchain.com/). Each folder covers one core concept, and the numbered files build on each other.

## Topics

| # | Folder | What it covers |
|---|--------|----------------|
| 1 | [`1.langchain-models`](1.langchain-models) | LLMs, chat models, and embedding models from several providers |
| 2 | [`2.langchain-prompts`](2.langchain-prompts) | Prompt templates, chat messages, chat history, and a Streamlit UI |
| 3 | [`3.langchain-outputs`](3.langchain-outputs) | Structured output (TypedDict, Pydantic, JSON Schema) and output parsers |
| 4 | [`4.langchain-chains`](4.langchain-chains) | Simple, sequential, parallel, and conditional chains built with LCEL |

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
pip install langchain-classic    # needed for structured-output-parser.py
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
```

## Running the examples

Run a script from inside its own folder. Some scripts read files with relative paths, such as `template.json` and `chat_history.txt`.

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
```

## Tech Stack

- **LangChain**: `langchain`, `langchain-core` (LCEL and Runnables)
- **Chain visualization**: `grandalf`
- **Providers**: OpenAI, Anthropic, Google Gemini, Hugging Face, Ollama
- **Embeddings and similarity**: `sentence-transformers`, `scikit-learn`, `numpy`
- **Validation**: `pydantic`
- **UI**: `streamlit`
- **Config**: `python-dotenv`
