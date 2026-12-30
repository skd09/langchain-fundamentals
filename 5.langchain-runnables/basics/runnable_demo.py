from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import PromptTemplate

# Initialize the LLM
model = OllamaLLM(model = "qwen3:4b-instruct")

# Create a Prompt Template
prompt = PromptTemplate(
    template='Suggest a catchy blog title about {topic}.',
    input_variables=['topic']
)

# Define the input
topic = input('Enter a topic: ')

# Format the prompt manually using PromptTemplate
formatted_prompt = prompt.format(topic=topic)

# Call the LLM directly
blog_title = model.invoke(formatted_prompt)

# Print the output
print('Generated Blog Title:', blog_title)