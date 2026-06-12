import os
from dotenv import load_dotenv
from pydantic import SecretStr

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings,ChatOpenAI
from langchain_qdrant import QdrantVectorStore

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not found")

loader = PyPDFLoader("resume.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=100
)

split_docs = splitter.split_documents(docs)

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-large",
    api_key=SecretStr(OPENAI_API_KEY)
)

vector_store = QdrantVectorStore.from_documents(
    documents=split_docs,
    embedding=embeddings,
    url="http://localhost:6333",
    collection_name="learning_langchain",
)

print("Done: documents stored in Qdrant")

retriver = QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333",
    collection_name="learning_langchain",
    embedding=embeddings
)

query = "who is Pratham Mehta"

relevant_chunks = retriver.similarity_search(
    query=query
)

print("Relevant Chunks",relevant_chunks)

SYSTEM_PROMPT = """
You are a helpful assistant that answers questions using ONLY the provided context chunks.

Rules:
- Use ONLY the context provided.
- If answer is not in context, say: "I don’t know based on the provided context."
- Do not use outside knowledge.
- Be concise and factual.
- Combine relevant chunks if needed.
- Do not mention "context" or "chunks".

Context:
{context}
"""

context = "\n\n".join([doc.page_content for doc in relevant_chunks])

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=SecretStr(OPENAI_API_KEY),
    temperature=0
)

messages = [
    ("system", SYSTEM_PROMPT.format(context=context)),
    ("user", query)
]

response = llm.invoke(messages)

print("\nAnswer:\n", response.content)