import os

import streamlit as st
from openai import OpenAI, OpenAIError

# vLLM speaks the OpenAI API, so the standard client works. It has no key: the port is private.
client = OpenAI(
    base_url=os.environ.get("VLLM_URL", "http://localhost:8000/v1"),
    api_key="not-needed",
    timeout=300,
    max_retries=0,
)

st.set_page_config(page_title="Self-hosted LLM chat")
st.title("Self-hosted LLM chat")

try:
    model = client.models.list().data[0].id
except OpenAIError as e:
    st.error(f"The model server is not reachable: {e}")
    st.stop()

messages = st.session_state.setdefault("messages", [])

with st.sidebar:
    st.caption(f"Model: {model}")
    temperature = st.slider("Temperature", 0.0, 2.0, 0.7, 0.05)
    top_p = st.slider("Top-p", 0.05, 1.0, 0.95, 0.05)
    if st.button("Clear chat"):
        messages.clear()

for m in messages:
    st.chat_message(m["role"]).write(m["content"])

if prompt := st.chat_input("Ask something"):
    st.chat_message("user").write(prompt)
    question = {"role": "user", "content": prompt}
    try:
        # shortcut: sends the whole history, trim it if chats outgrow the model's context length
        stream = client.chat.completions.create(
            model=model,
            messages=[*messages, question],
            temperature=temperature,
            top_p=top_p,
            stream=True,
            max_tokens=300,
        )
        answer = st.chat_message("assistant").write_stream(stream)
    except OpenAIError as e:
        st.error(f"The model could not answer. If the chat is long, clear it and retry. ({e})")
    else:
        messages += [question, {"role": "assistant", "content": answer}]
