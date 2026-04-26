import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load .env file
load_dotenv()

class GeminiClient:
    def __init__(self, model_id: str = "gemini-3-flash-preview"):
        """Initializes the Gemini API client using the 2026 stable-preview model."""
        api_key = os.getenv("GEMINI_API_KEY")
        
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in .env file.")

        # Initialize the Client with the specific v1beta endpoint
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(api_version="v1beta")
        )
        self.model_id = model_id

    def generate(self, prompt: str):
        """Generates a response using the modern SDK."""
        print(f"Generated prompt for LLM ({self.model_id}):\n{prompt}")
        print("=" * 50)

        try:
            # Generate content using the new client-based approach
            response = self.client.models.generate_content(
                model=self.model_id,
                contents=prompt
            )
            
            if response.text:
                return response.text
            return "Response returned but contained no text (possible safety block)."

        except Exception as e:
            # Detailed error reporting
            return f"Error connecting to Gemini: {e}"

# --- Execution ---
if __name__ == "__main__":
    # gemini-3-flash-preview is the most reliable current model ID
    gemini = GeminiClient()
    print(gemini.generate("Explain why I should use Gemini 3 for AI automation."))