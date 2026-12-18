import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="DocQA", page_icon="📄")
st.title("📄 DocQA: ask your documents")

with st.sidebar:
    st.header("Upload")
    files = st.file_uploader("Text or Markdown files", type=["txt", "md"], accept_multiple_files=True)
    if st.button("Index files") and files:
        for f in files:
            text = f.read().decode("utf-8", errors="ignore")
            r = httpx.post(f"{API_URL}/documents", json={"doc_id": f.name, "text": text}, timeout=30)
            st.success(f"{f.name}: {r.json().get('chunks', 0)} chunks") if r.is_success else st.error(r.text)
    try:
        st.caption("Indexed: " + (", ".join(httpx.get(f"{API_URL}/documents", timeout=10).json()) or "none"))
    except httpx.HTTPError:
        st.warning("API not reachable")

question = st.text_input("Your question")
if st.button("Ask") and question:
    r = httpx.post(f"{API_URL}/ask", json={"question": question}, timeout=60)
    if r.is_success:
        data = r.json()
        st.subheader("Answer")
        st.write(data["answer"])
        st.caption(f"mode: {data['mode']}")
        with st.expander("Sources"):
            for s in data["sources"]:
                st.markdown(f"**{s['doc_id']}** (score {s['score']})")
                st.write(s["text"])
    else:
        st.error(r.text)
