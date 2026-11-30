"""Interface de démo (bonus) : réponse, sources et trace de l'agent.

uv run streamlit run app.py
"""
import streamlit as st

from rag.agent import answer

st.set_page_config(page_title="Assistant droit du travail", layout="wide")
st.title("Assistant droit du travail — fiches Service-Public")
st.caption("RAG hybride (BM25 + dense + reranking) et agent à outils, 100 % local")

q = st.text_input("Votre question", "Combien de fois un CDD peut-il être renouvelé ?")
if st.button("Demander") and q:
    with st.spinner("Recherche et génération…"):
        r = answer(q)
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Réponse")
        (st.success if r["answerable"] else st.warning)(r["answer"])
        st.subheader("Sources citées")
        for doc_id, url in zip(r["cited_sources"], r["cited_urls"]):
            st.markdown(f"- [{doc_id}]({url})")
        if not r["cited_sources"]:
            st.write("Aucune")
    with right:
        st.subheader("Mesures")
        st.metric("Latence", f"{r['latency_s']} s")
        st.metric("Tokens entrée / sortie", f"{r['tokens_in']} / {r['tokens_out']}")
        st.metric("Coût", f"{r['cost_usd']} $")
        st.subheader("Trace de l'agent")
        for i, call in enumerate(r["tool_calls"], 1):
            st.code(f"{i}. {call['name']}({call['args']})")
        st.write("Documents retrouvés :", ", ".join(r["retrieved_doc_ids"]))
        st.write("JSON valide :", r["json_valid"], "· stop :", r["stop_reason"])
