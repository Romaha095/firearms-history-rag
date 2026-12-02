import os
import time

import streamlit as st

from api_client import ApiError, normalize_url, pdf_url, request_json


st.set_page_config(page_title="Firearms History Research", page_icon="📚", layout="wide")
st.title("Firearms History Research")
st.caption("Explore the collection and find answers supported by PDF sources.")

with st.sidebar:
    st.header("Connection")
    server_input = st.text_input("Server API URL", value=os.environ.get("RAG_API_URL", "http://127.0.0.1:8000"))
    st.caption("Connect through your SSH tunnel before asking a question.")
    try:
        server_url = normalize_url(server_input)
    except ValueError as error:
        st.error(str(error))
        st.stop()
    if st.button("Check connection"):
        try:
            health = request_json(server_url, "GET", "/health", timeout=5)
            st.success("All models are ready." if health.get("status") == "ready" else "Server responded.")
        except ApiError as error:
            st.error(str(error))
    use_ontology = st.toggle("Use ontology", value=True)
    st.divider()
    st.caption("Answers are checked automatically against cited excerpts. Review the sources for important claims.")

try:
    corpus = request_json(server_url, "GET", "/documents", timeout=8)["documents"]
except (ApiError, KeyError, TypeError) as error:
    corpus = []
    st.warning(f"Could not load the document list: {error}")

ask_tab, corpus_tab = st.tabs(["Ask", "Collection"])
with ask_tab:
    with st.form("ask_form"):
        question = st.text_area("Your question", placeholder="For example: How did smokeless powder influence rifle development?", max_chars=4000, height=120)
        choices = {item["document_id"]: item for item in corpus}
        selected = st.multiselect("Limit to documents (optional)", options=list(choices), format_func=lambda key: f"{key} — {choices[key]['title']}" if choices[key].get("title") else key)
        submitted = st.form_submit_button("Find an answer", type="primary")
    if submitted:
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            payload = {"question": question, "ontology": use_ontology}
            if selected:
                payload["document_ids"] = selected
            try:
                with st.spinner("Searching the collection and checking the answer. This may take a few minutes."):
                    started = time.perf_counter()
                    response = request_json(server_url, "POST", "/ask", payload)
                    request_seconds = time.perf_counter() - started
                st.session_state["answer"] = {"response": response, "question": question, "server_url": server_url, "request_seconds": request_seconds}
            except ApiError as error:
                st.session_state.pop("answer", None)
                st.error(str(error))
    stored = st.session_state.get("answer")
    if stored:
        result = stored["response"]
        status = result.get("status")
        st.subheader("Answer")
        st.caption(stored["question"])
        timing = result.get("timing")
        if timing:
            with st.expander("Response time"):
                st.write(f"Client request: {stored.get('request_seconds', 0):.1f} s · Server: {timing.get('server_seconds', 0):.1f} s")
                for number, item in enumerate(timing.get("passes", []), 1):
                    st.write(f"Pass {number}: search {item.get('search_seconds', 0):.1f} s · generation {item.get('generation_seconds', 0):.1f} s · {item.get('claim_checks', 0)} claim checks {item.get('claim_judge_seconds', 0):.1f} s · answer check {item.get('whole_answer_judge_seconds', 0):.1f} s · review {item.get('feedback_seconds', 0):.1f} s · partial answer check {item.get('partial_judge_seconds', 0):.1f} s")
        if status == "judge_approved" and result.get("judge_checked") is True:
            st.success("Checked against the cited excerpts by an automated judge.")
            if result.get("partial_answer"):
                st.info("Some statements were omitted after the evidence check; this answer may be incomplete.")
            evidence = {item["id"]: item for item in result.get("evidence", [])}
            for claim in result.get("claims", []):
                st.write(claim.get("text", ""))
                columns = st.columns(min(len(claim.get("citations", [])), 4) or 1)
                for position, identifier in enumerate(claim.get("citations", [])):
                    item = evidence.get(identifier)
                    if not item:
                        st.error("A cited source is missing from the response.")
                        continue
                    try:
                        link = pdf_url(stored["server_url"], item["document_id"], item["pdf_page_number"])
                        columns[position % len(columns)].link_button(f"{item['document_id']} · page {item['pdf_page_number']}", link)
                    except (ValueError, KeyError):
                        st.error("A cited source has an invalid page reference.")
            st.subheader("Source excerpts")
            for identifier, item in evidence.items():
                with st.expander(f"{identifier} · {item['document_id']} · PDF page {item['pdf_page_number']}"):
                    st.text(item.get("excerpt", ""))
        elif status == "insufficient_evidence":
            st.info("There is not enough evidence in the retrieved sources to answer this question.")
        elif status == "judge_rejected":
            st.warning("The answer did not pass the evidence check. Try a more specific question.")
        else:
            st.error("The server returned an unexpected answer status.")

with corpus_tab:
    st.subheader("Collection")
    if corpus:
        st.caption(f"{len(corpus)} registered documents")
        for item in corpus:
            label = f"{item['document_id']} — {item['title']}" if item.get("title") else item["document_id"]
            with st.expander(label):
                st.write(f"PDF pages: {item.get('page_count') or 'Unknown'}")
                if item.get("publication_type"):
                    st.write(f"Type: {item['publication_type']}")
                st.link_button("Open PDF", pdf_url(server_url, item["document_id"], 1))
    else:
        st.info("The collection is unavailable until the server connection is working.")
