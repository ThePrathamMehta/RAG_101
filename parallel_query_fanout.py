import os
import json
import re
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor
from pydantic import SecretStr

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# =========================
# 1. ENV SETUP
# =========================
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not found")


# =========================
# 2. LOAD PDF
# =========================
loader = PyPDFLoader("resume.pdf")
docs = loader.load()


# =========================
# 3. SPLIT CHUNKS
# =========================
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=100
)

split_docs = splitter.split_documents(docs)


# =========================
# 4. EMBEDDINGS
# =========================
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-large",
    api_key=SecretStr(OPENAI_API_KEY)
)


# =========================
# 5. STORE IN QDRANT
# =========================
vector_store = QdrantVectorStore.from_documents(
    documents=split_docs,
    embedding=embeddings,
    url="http://localhost:6333",
    collection_name="query_transformation"
)

print("✅ Documents stored in Qdrant")


# =========================
# 6. RETRIEVER
# =========================
retriever = QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333",
    collection_name="query_transformation",
    embedding=embeddings
)


# =========================
# 7. LLM
# =========================
llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=SecretStr(OPENAI_API_KEY),
    temperature=0
)


# =========================
# 8. QUERY TRANSFORMATION
# =========================
def generate_queries(query: str):
    prompt = f"""
You are a query rewriting system.

Generate 4 search queries for a resume/document database.

Rules:
- Short queries
- Different perspectives (education, experience, skills, identity)
- Do NOT answer the question
- Output ONLY valid JSON list

Question: {query}

Return format:
["q1", "q2", "q3", "q4"]
"""

    response = llm.invoke(prompt).content

    try:
        return json.loads(response)
    except:
        match = re.search(r"\[.*\]", response, re.S)
        if match:
            try:
                return json.loads(match.group())
            except:
                pass

    return [query]


# =========================
# 9. PARALLEL FANOUT RETRIEVAL
# =========================
def retrieve_parallel(queries, retriever):
    results = []

    def search(q):
        return retriever.similarity_search(q, k=3)

    with ThreadPoolExecutor() as executor:
        futures = [executor.submit(search, q) for q in queries]

        for f in futures:
            results.extend(f.result())

    return results


# =========================
# 10. DEDUPLICATION
# =========================
def deduplicate_docs(docs):
    seen = set()
    unique_docs = []

    for doc in docs:
        key = doc.page_content.strip()
        if key not in seen:
            seen.add(key)
            unique_docs.append(doc)

    return unique_docs


# =========================
# 11. SYSTEM PROMPT
# =========================
SYSTEM_PROMPT = """
You are a helpful assistant that answers ONLY using the provided context.

Rules:
- Use ONLY the context below
- If answer not found, say: "I don’t know based on the provided context."
- Be concise and factual
- Do NOT mention context or chunks

Context:
{context}
"""


# =========================
# 12. QUERY PIPELINE
# =========================
query = "who is Pratham Mehta"

# Step 1: expand query
queries = generate_queries(query)
print("\nGenerated Queries:\n", queries)

# Step 2: parallel retrieval
all_chunks = retrieve_parallel(queries, retriever)

# Step 3: deduplicate
relevant_chunks = deduplicate_docs(all_chunks)[:10]

print("\nRetrieved Chunks:\n", relevant_chunks)


# =========================
# 13. BUILD CONTEXT
# =========================
context = "\n\n".join([doc.page_content for doc in relevant_chunks])


# =========================
# 14. FINAL ANSWER
# =========================
messages = [
    ("system", SYSTEM_PROMPT.format(context=context)),
    ("user", query)
]

response = llm.invoke(messages)

print("\nANSWER:\n", response.content)