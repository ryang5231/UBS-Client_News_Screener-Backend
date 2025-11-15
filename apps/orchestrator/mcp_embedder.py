import os
import sys
import json
import openai
from datetime import datetime, timezone
from common.paths import get_config_path
import yaml

# -------------------------
# Load Config
# -------------------------
with open(get_config_path("orchestrator.yaml")) as f:
    cfg = yaml.safe_load(f)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBED_MODEL = cfg["tools"]["openai"].get("embedding_model", "text-embedding-3-small")

if not OPENAI_API_KEY:
    sys.exit(1)

openai.api_key = OPENAI_API_KEY
openai.api_type = "openai"
openai.api_base = "https://api.openai.com/v1"


# -------------------------
# Embedding Function
# -------------------------
def create_embedding(text: str):
    """
    Generate embeddings using OpenAI's API.
    """
    try:
        if not text or not isinstance(text, str):
            raise ValueError("Input text must be a non-empty string")

        response = openai.embeddings.create(
            model=EMBED_MODEL,
            input=text,
            encoding_format="float",  # Explicitly request float format
        )

        # Handle the response more robustly
        if not hasattr(response, "data") or not response.data:
            raise ValueError("No embedding data in response")

        embedding_data = response.data[0]
        if not hasattr(embedding_data, "embedding"):
            raise ValueError("Unexpected response format from embedding API")

        return embedding_data.embedding

    except Exception as e:
        raise Exception(f"Failed to generate embedding: {str(e)}")


# -------------------------
# Main Dispatcher
# -------------------------
def embed(params):
    """
    Handles embedding of multiple texts.
    Expects params = {"texts": ["...", "..."]}
    """
    texts = params.get("texts", [])
    results = []

    for t in texts:
        try:
            emb = create_embedding(t)
            results.append(
                {
                    "text": t,
                    "embedding": emb,
                    "created_at": datetime.now(timezone.utc).isoformat() + "Z",
                }
            )
        except Exception as e:
            results.append({"text": t, "error": str(e)})

    return {"result": results}


DISPATCH = {"embed": embed}


# -------------------------
# Entry point
# -------------------------
def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
            fn = DISPATCH.get(msg.get("method"))
            if not fn:
                sys.stdout.write(json.dumps({"error": "unknown method"}) + "\n")
            else:
                sys.stdout.write(json.dumps(fn(msg.get("params", {}))) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"error": str(e)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
