import hashlib

import streamlit as st

from src.attachments import SUPPORTED_TYPES, AttachmentError, prepare_attachment, read_attachment
from src.chat import answer_question
from src.config import ATTACHMENT_DOCUMENT_TOKENS, ATTACHMENT_IMAGE_TOKENS, ATTACHMENT_PDF_MAX_PAGES

st.set_page_config(page_title="Director Indra", page_icon="🎬", layout="wide")
st.title("Director Indra")
st.caption("A local story teacher and coach grounded in The Anatomy of Story.")

if "history" not in st.session_state:
    st.session_state.history = []
if "messages" not in st.session_state:
    st.session_state.messages = []
if "attachment" not in st.session_state:
    st.session_state.attachment = None
if "attachment_error" not in st.session_state:
    st.session_state.attachment_error = None
if "attachment_key" not in st.session_state:
    st.session_state.attachment_key = None
if "attachment_used" not in st.session_state:
    st.session_state.attachment_used = False
if "uploader_id" not in st.session_state:
    st.session_state.uploader_id = 0


def reset_attachment() -> None:
    st.session_state.attachment = None
    st.session_state.attachment_error = None
    st.session_state.attachment_key = None
    st.session_state.attachment_used = False


def attachment_status(attachment) -> str:
    if attachment.ready:
        return f"{attachment.name} · {attachment.tokens} / {attachment.limit} tokens"
    return f"{attachment.name} · will be read when you send a message (up to {attachment.limit} tokens)"


with st.sidebar:
    st.header("Attachment")
    uploaded = st.file_uploader(
        "Attach a document or image",
        type=SUPPORTED_TYPES,
        key=f"uploader_{st.session_state.uploader_id}",
    )
    if uploaded is None:
        reset_attachment()
    else:
        data = uploaded.getvalue()
        key = (uploaded.name, hashlib.sha256(data).hexdigest())
        if key != st.session_state.attachment_key:
            reset_attachment()
            st.session_state.attachment_key = key
            try:
                st.session_state.attachment = prepare_attachment(uploaded.name, data)
            except AttachmentError as exc:
                st.session_state.attachment_error = str(exc)
    attachment_panel = st.empty()
    st.caption(
        f"Up to 5 MB. Documents: {ATTACHMENT_DOCUMENT_TOKENS} tokens, PDFs up to {ATTACHMENT_PDF_MAX_PAGES} pages. "
        f"Images: described in up to {ATTACHMENT_IMAGE_TOKENS} tokens."
    )

    st.header("How to use")
    st.write("Ask a teaching question about Truby's book, ask me to coach your premise, characters, plot, or scenes, or just say hi and chat.")
    st.write("Answers stay grounded in retrieved passages and cite chapter, section, and page.")
    if st.button("Clear conversation"):
        st.session_state.history = []
        st.session_state.messages = []
        reset_attachment()
        st.session_state.uploader_id += 1
        st.rerun()


def render_attachment_panel() -> None:
    with attachment_panel.container():
        attachment = st.session_state.attachment
        if st.session_state.attachment_error:
            st.error(st.session_state.attachment_error)
        elif attachment is not None:
            if attachment.image is not None:
                st.image(attachment.image, width=220)
            st.success(attachment_status(attachment))
            if attachment.note:
                st.caption(attachment.note)
            if attachment.ready:
                with st.expander("What Indra reads"):
                    st.text(attachment.text)


render_attachment_panel()


def render_user_message(message: dict) -> None:
    st.write(message["content"])
    if message.get("attachment"):
        st.caption(f"📎 {message['attachment']}")


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            st.markdown(message["content"])
        else:
            render_user_message(message)

prompt = st.chat_input("Say hi, ask about the book, or ask me to coach your story")
if prompt and st.session_state.attachment_error:
    st.error(f"Remove or replace the attachment first. {st.session_state.attachment_error}")
elif prompt:
    attachment = st.session_state.attachment
    user_message = {"role": "user", "content": prompt}
    if attachment is not None:
        user_message["attachment"] = attachment.name
    st.session_state.messages.append(user_message)
    with st.chat_message("user"):
        render_user_message(user_message)
    with st.chat_message("assistant"):
        progress = st.progress(0.0, text="Reading the question...")

        def on_progress(message: str, value: float) -> None:
            clamped = min(max(value, 0.0), 1.0)
            progress.progress(clamped, text=message)

        try:
            if attachment is not None:
                on_progress("Reading your attachment", 0.03)
                try:
                    read_attachment(attachment)
                except AttachmentError as exc:
                    result = {"mode": "error", "answer": str(exc), "passages": [], "sections": None}
                else:
                    render_attachment_panel()
                    result = answer_question(
                        prompt,
                        st.session_state.history,
                        on_progress=on_progress,
                        attachment=attachment,
                        attachment_is_new=not st.session_state.attachment_used,
                    )
                    st.session_state.attachment_used = True
            else:
                result = answer_question(
                    prompt,
                    st.session_state.history,
                    on_progress=on_progress,
                )
        finally:
            progress.empty()
        st.markdown(result["answer"])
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
    if result["mode"] != "error":
        st.session_state.history.append({"role": "user", "content": prompt})
        st.session_state.history.append({"role": "assistant", "content": result["answer"]})
