"""Interface de démo : réponse, phrase citée, sources et trace de l'agent.

uv run streamlit run app.py
Les modèles sont chargés une seule fois au démarrage (hors chronométrage).
"""
import streamlit as st

from rag import agent

st.set_page_config(page_title="Assistant droit du travail", layout="wide")


@st.cache_resource(show_spinner="Chargement de l'index et des modèles (une seule fois)…")
def _ready():
    agent.warmup()
    return True


_ready()
st.title("Assistant droit du travail — fiches Service-Public")
st.caption("RAG hybride (BM25 + dense + reranking) et agent à outils, 100 % local")

q = st.text_input("Votre question", "Combien de fois un CDD peut-il être renouvelé ?")
mode = st.radio("Mode", ["agent", "workflow"], horizontal=True,
                help="workflow : une recherche sur la question, sans décision du modèle")
if st.button("Demander") and q:
    with st.spinner("Recherche et génération…"):
        r = agent.answer(q, mode=mode)
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Réponse")
        (st.success if r["answerable"] else st.warning)(r["answer"])
        if r["guardrail"]:
            st.info({"prompt_injection": "Garde-fou : tentative d'injection détectée, "
                                         "aucun appel au modèle.",
                     "low_relevance": "Garde-fou : aucune fiche proche de la question, "
                                      "aucun appel au modèle."}[r["guardrail"]])
        if r["answerable"] and r["evidence"]:
            if r["grounded"]:
                st.markdown(f"**Phrase citée** ({r['evidence_doc']}, retrouvée mot pour mot) :")
                st.caption(f"« {r['evidence']} »")
            else:
                st.error("Phrase citée introuvable dans les extraits lus : réponse à vérifier.")
        st.subheader("Sources citées")
        for doc_id, url in zip(r["cited_sources"], r["cited_urls"]):
            st.markdown(f"- [{doc_id}]({url})")
        if not r["cited_sources"]:
            st.write("Aucune")
    with right:
        st.subheader("Mesures")
        st.metric("Latence", f"{r['latency_s']} s", help=f"dont LLM : {r['llm_latency_s']} s")
        st.metric("Tokens entrée / sortie", f"{r['tokens_in']} / {r['tokens_out']}")
        st.metric("Appels au LLM", r["llm_calls"])
        st.metric("Coût", f"{r['cost_usd']} $", help="modèles locaux : coût API nul")
        st.subheader("Trace de l'agent")
        for i, c in enumerate(r["tool_calls"], 1):
            flag = f" ✗ {c['error']}" if c.get("error") else ""
            forced = " (forcée)" if c.get("forced") else ""
            st.code(f"{i}. {c['name']}({c['args']}){forced}{flag}")
        st.write(f"Arrêt : {r['agent_stop']} · étapes : {r['steps']} · "
                 f"JSON valide : {r['json_valid']} · stop : {r['stop_reason']}")
        with st.expander("Extraits lus (score du reranker)"):
            for c in r["contexts"]:
                score = f"{c['score']:.2f}" if c.get("score") is not None else "—"
                st.markdown(f"**{score}** · {c['doc_id']} · `{c['chunk_id']}`")
                st.caption(c["text"][:400])
