import streamlit as st

from src.chat import answer_question

st.set_page_config(page_title="Director Indra", page_icon="🎬", layout="wide")
st.title("Director Indra")
st.caption("A local story teacher and coach grounded in The Anatomy of Story.")

with st.sidebar:
    st.header("How to use")
    st.write("Ask a teaching question about Truby's book, or ask me to coach your premise, characters, plot, or scenes.")
    st.write("Answers stay grounded in retrieved passages and cite chapter, section, and page.")
    if st.button("Clear conversation"):
        st.session_state.history = []
        st.session_state.messages = []
        st.rerun()

if "history" not in st.session_state:
    st.session_state.history = []
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

prompt = st.chat_input("Ask about the book, or ask me to coach your story")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)
    with st.chat_message("assistant"):
        progress = st.progress(0.0, text="Reading the question...")

        def on_progress(message: str, value: float) -> None:
            clamped = min(max(value, 0.0), 1.0)
            progress.progress(clamped, text=message)

        try:
            result = answer_question(
                prompt,
                st.session_state.history,
                on_progress=on_progress,
            )
        finally:
            progress.empty()
        st.write(result["answer"])
        if result["passages"]:
            with st.expander("Retrieved passages"):
                for passage in result["passages"]:
                    st.markdown(
                        f"**Ch {passage['chapter']} · {passage['section']} · "
                        f"pp. {passage['page_start']}-{passage['page_end']} · "
                        f"score {passage['score']:.2f}**"
                    )
                    st.write(passage["text"][:1200])
    st.session_state.messages.append({"role": "assistant", "content": result["answer"]})
    st.session_state.history.append({"role": "user", "content": prompt})
    st.session_state.history.append({"role": "assistant", "content": result["answer"]})
