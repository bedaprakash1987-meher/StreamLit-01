from openai import AzureOpenAI
from typing import List, Dict, Any, Tuple
import config
from rag_engine import RAGEngine
from classifier import QueryClassifier

class SmartSupportCopilot:
    def __init__(self, rag_engine: RAGEngine = None):
        self.client = AzureOpenAI(
            azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
            api_key=config.AZURE_OPENAI_API_KEY,
            api_version=config.CHAT_API_VERSION
        )
        self.rag_engine = rag_engine if rag_engine else RAGEngine()
        self.classifier = QueryClassifier()

    def resolve_query_context(self, current_query: str, chat_history: List[Dict[str, str]]) -> str:
        """Resolve a follow-up query by rewriting it using conversational history to make it self-contained."""
        if not chat_history:
            return current_query

        # Build a conversation representation for the rewriting prompt
        history_str = ""
        for msg in chat_history[-4:]: # Use last 4 messages for context density
            role = "User" if msg["role"] == "user" else "Assistant"
            history_str += f"{role}: {msg['content']}\n"

        prompt = (
            "Given the conversation history and the latest user query, rewrite the user query into a single, "
            "independent, self-contained search query that captures all necessary context (like device models, "
            "specific issues, etc.) from the conversation history.\n\n"
            f"Conversation History:\n{history_str}\n"
            f"Latest User Query: {current_query}\n\n"
            "If the query is already independent and does not refer to previous context, return it exactly as-is.\n"
            "Otherwise, return only the rewritten query text. Do not add any preamble, quotes, or explanation."
        )

        try:
            response = self.client.chat.completions.create(
                model=config.CHAT_DEPLOYMENT_NAME,
                messages=[
                    {"role": "system", "content": "You are a helpful query refinement assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                max_tokens=100
            )
            rewritten = response.choices[0].message.content.strip()
            return rewritten if rewritten else current_query
        except Exception as e:
            print(f"Error resolving query context: {str(e)}")
            return current_query

    def generate_response(self, query: str, chat_history: List[Dict[str, str]] = None) -> Dict[str, Any]:
        """Main method that handles classification, context retrieval, prompt selection, and LLM call."""
        if chat_history is None:
            chat_history = []

        # 1. Resolve query context for RAG and Classification
        resolved_query = self.resolve_query_context(query, chat_history)
        
        # 2. Classify query type (Troubleshooting / Product Comparison / General Knowledge)
        query_type = self.classifier.classify(resolved_query)
        
        # 3. Retrieve relevant context from RAG
        retrieved_contexts = self.rag_engine.retrieve_context(resolved_query, top_k=3)
        
        # Format context for the LLM
        context_str = ""
        if retrieved_contexts:
            for idx, c in enumerate(retrieved_contexts):
                context_str += f"[Source {idx+1}: {c['source']} (Chunk {c['chunk_index']})]\n{c['content']}\n\n"
        else:
            context_str = "No specific reference documents found in the database. Use general knowledge if necessary, but clarify that it is not sourced from the manual."

        # 4. Formulate Prompt based on Classified Query Type
        system_prompt = self._get_system_prompt_for_type(query_type)
        
        user_content = (
            f"Context Documents:\n{context_str}\n"
            f"User Query: {resolved_query}\n\n"
            f"Please answer the user's query following the structure requested in the system prompt."
        )

        messages = [
            {"role": "system", "content": system_prompt}
        ]
        
        # Add conversation history to LLM to preserve flow, but keep it concise
        for msg in chat_history[-4:]:
            messages.append({"role": msg["role"], "content": msg["content"]})
            
        messages.append({"role": "user", "content": user_content})

        try:
            response = self.client.chat.completions.create(
                model=config.CHAT_DEPLOYMENT_NAME,
                messages=messages,
                temperature=0.2
            )
            llm_response = response.choices[0].message.content.strip()
        except Exception as e:
            llm_response = f"An error occurred while generating the response from the LLM: {str(e)}"

        return {
            "query": query,
            "resolved_query": resolved_query,
            "query_type": query_type,
            "response": llm_response,
            "sources": retrieved_contexts
        }

    def _get_system_prompt_for_type(self, query_type: str) -> str:
        """Select appropriate system prompt templates based on query classification."""
        if query_type == "Troubleshooting":
            return (
                "You are an expert Samsung and consumer electronics support technician.\n"
                "You must assist the customer with their technical problem using the provided context.\n\n"
                "CRITICAL: Your response MUST be strictly structured into EXACTLY these three sections:\n\n"
                "### Possible Causes\n"
                "- [Detail 1 or 2 specific reasons why this issue might occur based on the context]\n\n"
                "### Step-by-Step Solution\n"
                "1. [Detail the first action the user should take]\n"
                "2. [Detail the next action]\n"
                "...\n\n"
                "### When to Escalate\n"
                "- [Provide specific indicators/scenarios where the user must escalate to a service center or human support]\n\n"
                "RULES:\n"
                "- Start your response with a confidence hint, such as: 'Based on the support manual...' or 'Based on the device documentation...'.\n"
                "- Reference the document source in the text when applicable.\n"
                "- Ground all recommendations in the provided context."
            )
            
        elif query_type == "Product Comparison":
            return (
                "You are an expert consumer electronics shopping consultant.\n"
                "You must compare the models/devices specified by the user based on the provided context.\n\n"
                "CRITICAL: Your response MUST be strictly structured into EXACTLY these three sections:\n\n"
                "### Feature Comparison Table\n"
                "[Create a clean markdown table comparing specifications such as battery capacity, processor, display, cameras, etc.]\n\n"
                "### Key Differences\n"
                "- [Highlight key spec differences, advantages, and disadvantages of each based on the context]\n\n"
                "### Recommendation\n"
                "- [Provide specific recommendations for who should buy which model (e.g. budget, features, AI, longevity)]\n\n"
                "RULES:\n"
                "- Start your response with a confidence hint, such as: 'Based on product specifications...' or 'Based on available documentation...'.\n"
                "- Ground all specs and differences strictly in the provided documents."
            )
            
        else: # General Knowledge
            return (
                "You are a helpful customer service agent for consumer electronics.\n"
                "You must answer the customer's general inquiry using the provided context.\n\n"
                "CRITICAL: Your response MUST be strictly structured into EXACTLY these three sections:\n\n"
                "### Direct Answer\n"
                "[Provide a clear, brief, direct answer to the user's question]\n\n"
                "### Explanation\n"
                "[Provide a detailed explanation or background context based on the documentation]\n\n"
                "### Additional Notes\n"
                "- [Provide any warnings, alternative settings, or related FAQs from the context]\n\n"
                "RULES:\n"
                "- Start your response with a confidence hint, such as: 'Based on the support documents...' or 'Based on available reference guides...'.\n"
                "- Ground your response in the provided context."
            )
