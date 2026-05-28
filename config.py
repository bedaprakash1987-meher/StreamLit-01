import os
import streamlit as st

# Helper to fetch configuration safely from Streamlit secrets, environment, or hardcoded defaults
def get_setting(key, default_value):
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.environ.get(key, default_value)

# Azure OpenAI settings
AZURE_OPENAI_ENDPOINT = get_setting("AZURE_OPENAI_ENDPOINT", "https://bedaprakash2026.openai.azure.com/")
AZURE_OPENAI_API_KEY = get_setting("AZURE_OPENAI_API_KEY", "G8fWsfRjNVynEfE1U2TfMkuqeqWQYk6r0gWAUozfQwcDiLk7kgp3JQQJ99CEACHYHv6XJ3w3AAABACOGANhN")

# Chat model settings
CHAT_DEPLOYMENT_NAME = get_setting("CHAT_DEPLOYMENT_NAME", "gpt-4o-mini")
CHAT_API_VERSION = get_setting("CHAT_API_VERSION", "2025-01-01-preview")

# Embedding model settings
EMBEDDING_DEPLOYMENT_NAME = get_setting("EMBEDDING_DEPLOYMENT_NAME", "text-embedding-3-small")
EMBEDDING_API_VERSION = get_setting("EMBEDDING_API_VERSION", "2023-05-15")

# File configuration
DEFAULT_KNOWLEDGE_FILE = "galaxy.txt"
