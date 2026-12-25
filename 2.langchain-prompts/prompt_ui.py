from langchain_ollama import ChatOllama
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

model = ChatOllama(model = "qwen3:4b-instruct")
st.header('Research Tool')

user_input = st.text_input('Enter your prompt')

if st.button('summarize'):
    result = model.inboled
    st.text('Some random text')