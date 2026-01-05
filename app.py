import pickle
import numpy as np
import pandas as pd
import faiss
import streamlit as st
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="Medical RAG Demo", page_icon="💬", layout="centered")

@st.cache_resource
def load_assets():
    with open("rag_artifacts/config.pkl", "rb") as f:
        config = pickle.load(f)

    df = pd.read_parquet("rag_artifacts/disease_rows.parquet")
    index = faiss.read_index("rag_artifacts/disease_index.faiss")

    model_name = (
        config.get("embedding_model")
        or config.get("embedding_model_name")
        or config.get("embedding_model_id")
        or "all-MiniLM-L6-v2"
    )

    embed_model = SentenceTransformer(model_name)
    return df, index, embed_model, config

df, index, embed_model, config = load_assets()

def retrieve_unique_names(query: str, k: int = 5, fetch_k: int = 40):
    q_emb = embed_model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(q_emb, fetch_k)

    seen = set()
    results = []

    for rank, idx in enumerate(indices[0]):
        name = df.loc[idx, "Name"]
        if name in seen:
            continue
        seen.add(name)

        results.append({
            "rank": len(results) + 1,
            "name": name,
            "distance": float(distances[0][rank]),
            "text": df.loc[idx, "doc_text"]
        })

        if len(results) >= k:
            break

    return results

def simple_rag_answer(query: str, k: int = 3):
    hits = retrieve_unique_names(query, k=k, fetch_k=60)

    lines = []
    lines.append("Here are a few conditions from the dataset that seem related to what you described:\n")

    for h in hits:
        name = h["name"]
        row = df[df["Name"] == name].iloc[0]

        symptoms = str(row["Symptoms"])
        treatments = str(row["Treatments"])
        contagious = row.get("Contagious", "")
        chronic = row.get("Chronic", "")

        lines.append(f"- **{name}**")
        lines.append(f"  - Common symptoms: {symptoms}")
        if treatments and treatments.lower() != "nan":
            lines.append(f"  - Common treatments: {treatments}")
        lines.append(f"  - Contagious: {contagious} | Chronic: {chronic}\n")

    lines.append("Safety note: I’m not a doctor. If symptoms are severe, getting worse, or you have trouble breathing, chest pain, fainting, or severe swelling, please seek urgent medical care.")
    return "\n".join(lines)

st.title("Medical RAG Demo Chatbot")
st.caption("Retrieval-based demo using a Kaggle disease symptoms + treatments dataset.")

if "history" not in st.session_state:
    st.session_state.history = []

user_msg = st.chat_input("Type your symptoms or question...")

if user_msg:
    st.session_state.history.append({"role": "user", "content": user_msg})
    answer = simple_rag_answer(user_msg, k=3)
    st.session_state.history.append({"role": "assistant", "content": answer})

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
