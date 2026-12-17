"""Part E4: Offline Airtel Care Console built with Streamlit."""
import json
import pandas as pd
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import ChunkIndex, answer_question


@st.cache_resource
def load_care_index():
    """Build the grounded KB chunk index and load selected RAG configuration once."""
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        cfg = json.load(f)
    kb = pd.read_csv("data/kb_articles.csv")
    return ChunkIndex(kb, strategy=cfg["strategy"]), cfg


def main():
    st.title("Airtel Care & Retention Console")
    if "history" not in st.session_state:
        st.session_state.history = []

    index, cfg = load_care_index()
    question = st.text_input("Ask the care desk", key="question")

    if st.button("Ask", key="ask"):
        decision = guard(question)
        if decision != "allow":
            msg = f"Blocked: {decision}"
            st.warning(msg)
            st.session_state.history.append({"question": question, "outcome": msg})
        else:
            ans = answer_question(index, question, k=cfg["k"], threshold=cfg["threshold"])
            if ans in (FALLBACK, REFUSAL):
                st.error(ans)
            else:
                st.success(ans)
            st.session_state.history.append({"question": question, "outcome": ans})

    st.sidebar.header("Session History")
    for item in st.session_state.history:
        st.sidebar.markdown(f"**Q:** {item['question']}\n\n**A:** {item['outcome']}")
        st.sidebar.divider()


if __name__ == "__main__":
    main()
