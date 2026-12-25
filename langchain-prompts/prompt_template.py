from langchain_ollama import ChatOllama
from dotenv import load_dotenv
import streamlit as st
from langchain_core.prompts import PromptTemplate, load_prompt

load_dotenv()


model = ChatOllama(model = "qwen3:4b-instruct")
st.header('Research Tool')

paper_input = st.selectbox('Select Research Paper Name', [
    "Select...", 
    "Attention is All You Need",
    "BERT: Pre-training of Deep Bidirectional Transgformers",
    "GPT-3: Language Models are Few-Shot Learners",
    "Diffusion Models Beat GANs on Image Synthesis"
])
style_input = st.selectbox('Enter Explanation Style', [
    "Begineer-Friendly",
    "Technical",
    "Code-Oriented",
    "Mathematical"
])
length_input = st.selectbox('Enter Explanation length', [
    "Short(1-2 paragraphs)",
    "Medium(3-5 paragraphs)",
    "Long(detailed explanation)"
])

template = load_prompt("template.json")

if st.button('summarize'):
    chain = template | model
    result = chain.invoke({
        'paper_input': paper_input,
        'style_input': style_input,
        'length_input': length_input,
    })
    # fill the placeholders
    # prompt = template.invoke({
    #     'paper_input': paper_input,
    #     'style_input': style_input,
    #     'length_input': length_input,
    # })
    # result = model.invoke(prompt)
    st.write(result.content)
    