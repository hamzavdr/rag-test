import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
import openai
import yaml
import os
from dotenv import load_dotenv
from typing import List, Dict

# --- 1. Configuration Loading ---
@st.cache_resource
def load_config(config_path="./config/config.yaml"):
    """Loads the configuration file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config

config = load_config()

# --- 2. RAG Client ---
class RagClient:
    """A simple client for retrieving documents from a ChromaDB collection."""
    def __init__(self, config: Dict):
        self.db_path = os.getenv("CHROMA_DB_DIR", config["retrieval"]["db_path"])
        self.collection_name = config["retrieval"]["collection"]
        self.embed_model_name = config["retrieval"]["embed_model"]
        self.k = config["retrieval"]["k"]

        # Initialize Chroma client and collection
        self.chroma_client = chromadb.PersistentClient(path=self.db_path)
        self.collection = self.chroma_client.get_collection(name=self.collection_name)

        # Load the embedding model
        self.embed_model = SentenceTransformer(self.embed_model_name)

    def retrieve(self, query: str) -> List[str]:
        """Embeds a query and retrieves the top-k most similar documents."""
        query_embedding = self.embed_model.encode(query, convert_to_tensor=False).tolist()

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=self.k
        )
        return results["documents"][0]

@st.cache_resource
def get_rag_client(config):
    """Initializes and caches the RAG client."""
    return RagClient(config)

rag_client = get_rag_client(config)

# --- 3. OpenAI Client and Chat Logic ---
try:
    # Load environment variables from .env file
    load_dotenv()
    openai.api_key = os.environ["OPENAI_API_KEY"]
except KeyError:
    st.error("`OPENAI_API_KEY` environment variable not set. Please set it to use the chatbot.")
    st.stop()

def get_openai_response(prompt: str):
    """Calls the OpenAI API and returns the response."""
    try:
        response = openai.chat.completions.create(
            model=config["openai"]["model"],
            messages=[{"role": "user", "content": prompt}],
            stream=True
        )
        return response
    except Exception as e:
        st.error(f"An error occurred with the OpenAI API: {e}")
        return None

# --- 4. Streamlit UI ---
st.title(config.get("app", {}).get("title", "RAG Chatbot"))

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Accept user input
if prompt := st.chat_input("What is your question?"):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    # Display user message in chat message container
    with st.chat_message("user"):
        st.markdown(prompt)

    # --- RAG + OpenAI Logic ---
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # 1. Retrieve context using the RAG client
            retrieved_docs = rag_client.retrieve(prompt)
            context = "\n\n---\n\n".join(retrieved_docs)

            # 2. Construct the prompt for OpenAI
            # For this basic example, we'll just prepend the context.
            # A more advanced implementation would use the templates from config.
            final_prompt = f"""
            Based on the following context, please answer the user's question.
            If the context does not contain the answer, say that you don't know.

            CONTEXT:
            {context}

            QUESTION:
            {prompt}
            """

            # 3. Get response from OpenAI
            response_stream = get_openai_response(final_prompt)
            if response_stream:
                response = st.write_stream(response_stream)
                st.session_state.messages.append({"role": "assistant", "content": response})

st.sidebar.markdown("---")
st.sidebar.markdown("**Debug Info**")
st.sidebar.markdown(f"**Chroma DB:** `{rag_client.db_path}`")
st.sidebar.markdown(f"**Collection:** `{rag_client.collection_name}`")
st.sidebar.markdown(f"**Embedding Model:** `{rag_client.embed_model_name}`")
st.sidebar.markdown(f"**OpenAI Model:** `{config['openai']['model']}`")