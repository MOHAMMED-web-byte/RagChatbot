# ============================
# 0. INSTALL (COLAB)
# ============================
!pip install -q faiss-cpu sentence-transformers google-generativeai openpyxl

# ============================
# 1. IMPORTS
# ============================
import os
import faiss
import numpy as np
import pandas as pd
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
from google.colab import files

# ============================
# 2. GEMINI API KEY
# ============================
os.environ["GEMINI_API_KEY"] = "AIzaSyB4uW5DVWQGGF69pzA5oDi-AYNt1tcB1Ng"
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
llm = genai.GenerativeModel("gemini-2.5-flash")

# ============================
# 3. UPLOAD EXCEL
# ============================
uploaded = files.upload()
file_name = list(uploaded.keys())[0]

df = pd.read_excel(file_name)
df.columns = df.columns.astype(str)

print("✅ Loaded columns:", list(df.columns))
print("📊 Total rows in Excel:", len(df))

# ============================
# 4. COLUMN SEMANTIC INDEX
# ============================
def build_column_docs(df):
    docs = []
    for col in df.columns:
        samples = df[col].dropna().astype(str).head(5).tolist()
        docs.append(f"{col}: {', '.join(samples)}")
    return docs

docs = build_column_docs(df)

embedder = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = embedder.encode(docs).astype("float32")

index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

# ============================
# 5. INTENT DETECTION
# ============================
def detect_intent(query):
    prompt = f"""
Classify intent into ONE of:
list, columns, filter, aggregate, summary

Query: {query}
Return only one word.
"""
    try:
        return llm.generate_content(prompt).text.strip().lower()
    except:
        return "summary"

# ============================
# 6. COLUMN RETRIEVAL
# ============================
def retrieve_columns(query, k=4):
    q_emb = embedder.encode([query]).astype("float32")
    _, idxs = index.search(q_emb, k)
    return [docs[i].split(":")[0] for i in idxs[0]]

# ============================
# 7. QUERY NORMALIZATION
# ============================
def normalize(query):
    return (
        query.lower()
        .replace("values", "")
        .replace("vales", "")
        .replace(",", " ")
        .strip()
    )

# ============================
# 8. ROW FILTERING (ENTITY SEARCH)
# ============================
def filter_rows(df, query):
    q = normalize(query)

    stop_words = [
        "is", "are", "was", "were", "here", "in",
        "name", "present", "exists", "exist", "does"
    ]
    for w in stop_words:
        q = q.replace(w, "")

    q = q.strip()

    mask = np.zeros(len(df), dtype=bool)
    for col in df.select_dtypes(include="object"):
        mask |= df[col].astype(str).str.lower().str.contains(q, na=False)

    return df[mask]

# ============================
# 9. AGGREGATION
# ============================
def aggregate(df, query, cols):
    col = cols[0]
    if not pd.api.types.is_numeric_dtype(df[col]):
        return "❌ Cannot aggregate non-numeric column."

    q = query.lower()
    if "sum" in q or "total" in q:
        return df[col].sum()
    if "average" in q or "mean" in q:
        return df[col].mean()
    if "max" in q:
        return df[col].max()
    if "min" in q:
        return df[col].min()
    if "count" in q:
        return df[col].count()

    return df[col].describe()

# ============================
# 10. ANSWER ENGINE (FIXED)
# ============================
def answer_query(df, query):
    query = normalize(query)
    intent = detect_intent(query)
    cols = retrieve_columns(query)

    # ALL columns explicitly requested
    if "all column" in query:
        return df.head(20)

    if intent == "columns":
        return list(df.columns)

    if intent == "list":
        selected = []
        for c in df.columns:
            if c.lower().replace(" ", "") in query.replace(" ", ""):
                selected.append(c)

        if selected:
            return df[selected].head(20)

        return df[cols].head(20)

    if intent == "filter":
        filtered = filter_rows(df, query)
        if filtered.empty:
            return "❌ No matching rows."
        return filtered[cols].head(10)

    if intent == "aggregate":
        return aggregate(df, query, cols)

    return df[cols].describe()

# ============================
# 11. CHAT LOOP
# ============================
print("\n💬 Ask questions about your Excel file")
print("Type: exit / exit it / quit to stop")

while True:
    q = input("\nAsk: ").strip()

    if q.lower() in ["exit", "exit it", "quit", "stop"]:
        print("👋 Exiting")
        break

    print("\nAnswer:\n", answer_query(df, q))
