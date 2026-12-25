from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
import os

os.environ['HF_HOME'] = 'NEW PATH FOR MODEL';
llm = HuggingFacePipeline.from_model_id(
    model_id = "Qwen/Qwen3-30B-A3B-Instruct-2507",
    task =  "text-generation",
    pipeline_kwargs = dict(
        temperature = 0.5,
        max_new_tokens = 100
    )
)

model = ChatHuggingFace(llm=llm)

result = model.invoke("What is the Captial of Canada?")

print(result.content)