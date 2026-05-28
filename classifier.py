import re
from openai import AzureOpenAI
import config

class QueryClassifier:
    def __init__(self):
        self.client = AzureOpenAI(
            azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
            api_key=config.AZURE_OPENAI_API_KEY,
            api_version=config.CHAT_API_VERSION
        )

    def classify_query_llm(self, query: str) -> str:
        """Classify user query into Troubleshooting, Product Comparison, or General Knowledge using LLM."""
        system_prompt = (
            "You are an assistant that classifies customer support queries for consumer electronics.\n"
            "Classify the input query into EXACTLY one of the following categories:\n"
            "- Troubleshooting: If the user is reporting a problem, bug, issue, error, or asking how to fix something (e.g., overheating, battery drain, reset, connection failure).\n"
            "- Product Comparison: If the user is asking to compare two or more devices, models, specifications, features, or seeking recommendations between models (e.g., S23 vs S24, which is better, differences).\n"
            "- General Knowledge: If the user is asking general questions, definitions, policy details, or simple explanations that do not involve fixing a bug or comparing products.\n\n"
            "Return only the name of the category: 'Troubleshooting', 'Product Comparison', or 'General Knowledge'. Do not write any other explanation or punctuation."
        )
        
        try:
            response = self.client.chat.completions.create(
                model=config.CHAT_DEPLOYMENT_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query}
                ],
                temperature=0.0,
                max_tokens=10
            )
            result = response.choices[0].message.content.strip()
            # Clean up the output in case the LLM returned extra characters
            for category in ["Troubleshooting", "Product Comparison", "General Knowledge"]:
                if category.lower() in result.lower():
                    return category
            return "General Knowledge"
        except Exception as e:
            print(f"Error in LLM classification: {str(e)}. Falling back to rules.")
            return self.classify_query_rules(query)

    def classify_query_rules(self, query: str) -> str:
        """Heuristic keyword-based fallback classifier."""
        q_lower = query.lower()
        
        # Product Comparison indicators
        comparison_keywords = [
            "vs", "versus", "compare", "comparison",
            "difference", "which is better", "better than"
        ]
        if any(kw in q_lower for kw in comparison_keywords):
            return "Product Comparison"
            
        # Troubleshooting indicators
        troubleshoot_keywords = [
            "issue", "problem", "error", "fix", "troubleshoot",
            "overheat", "hot", "drain", "reset", "not working",
            "not responding", "failed", "crash", "lag", "loop"
        ]
        if any(kw in q_lower for kw in troubleshoot_keywords):
            return "Troubleshooting"
            
        # Default category
        return "General Knowledge"

    def classify(self, query: str) -> str:
        """Main classification method."""
        return self.classify_query_llm(query)
