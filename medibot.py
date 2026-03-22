import os
from dotenv import load_dotenv
import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.schema import SystemMessage, HumanMessage
from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

# Load .env file
load_dotenv()

# Set Streamlit title and layout
st.set_page_config(page_title="Medical RAG Chatbot", page_icon="🧠")
st.title("🧠 Medical Assistant")
st.markdown("Ask any medical question. Answers are sourced from your uploaded PDF.")

# Initialize session_state for storing messages
if "messages" not in st.session_state:
    st.session_state.messages = []  # [{"role": "user"/"assistant", "content": "..."}]

# Load FAISS vector store
DB_FAISS_PATH = "vectorstore/db-faiss"
embedding_model = OpenAIEmbeddings(model="text-embedding-3-large")
db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)

# Preserve page numbers in metadata
for doc in db.docstore._dict.values():
    if "page_label" not in doc.metadata:
        doc.metadata["page_label"] = doc.metadata.get("page", "Unknown")

# Initialize LLM
llm = ChatOpenAI(model="gpt-4o", temperature=0.2)

# Set up the ContextualCompressionRetriever
base_retriever = db.as_retriever(search_kwargs={"k": 5})
compressor = LLMChainExtractor.from_llm(llm)
compression_retriever = ContextualCompressionRetriever(
    base_retriever=base_retriever,
    base_compressor=compressor
)

# Display previous chat messages
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"**🧑 You:** {msg['content']}")
    else:
        st.markdown(f"**🤖 Assistant:** {msg['content']}")

# Chat input (bound to session state so we can clear it)
query = st.text_input("💬 Your question:", key="query")

if query:
    # Save user query to history
    st.session_state.messages.append({"role": "user", "content": query})

    with st.spinner("🔍 Retrieving relevant context..."):
        search_results = compression_retriever.invoke(query)

    # Build context with page numbers
    context = "\n\n".join([
        f"Page Content: {result.page_content}\nPage Number: {result.metadata.get('page_label', 'Unknown')}"
        for result in search_results
    ])

    # Structured system prompt
    system_prompt = f"""
You are a helpful AI Medical Assistant.
Your answers must be based ONLY on the provided context from the PDF.
always include the correct page numbers in parentheses.

If the answer is not found in the context, reply with:
"I could not find relevant information in the provided document."

Context:
{context}
"""

    messages_for_llm = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=query)
    ]

    with st.spinner("🧠 Generating response..."):
        response = llm.invoke(messages_for_llm)

    # Save assistant response
    st.session_state.messages.append({"role": "assistant", "content": response.content})

    # Show assistant reply
    st.markdown(f"**🤖 Assistant:** {response.content}")

# Clear history button 
if st.button("🗑 Clear Chat History"):
    for key in ["messages", "query"]:
        if key in st.session_state:
            del st.session_state[key]
    st.rerun()


