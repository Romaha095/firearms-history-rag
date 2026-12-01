import argparse
import json
import urllib.error
import urllib.request


def request(base_url, path, body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(base_url + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description="Check four model endpoints through the forwarded server API.")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    status = request(base, "/health")
    print("Health:", status["status"], flush=True)
    for role in ("answer", "judge"):
        response = request(base, "/models/chat", {"model": role, "messages": [{"role": "user", "content": "Reply with the single word: ready"}], "max_tokens": 32})
        content = response["choices"][0]["message"].get("content")
        if not content or not content.strip():
            raise RuntimeError(f"{role} returned an empty response")
        print(f"{role}: {content.strip()}", flush=True)
    embeddings = request(base, "/models/embeddings", {"input": ["What is a rifle?"], "kind": "query"})
    if len(embeddings["vectors"]) != 1 or not embeddings["vectors"][0]:
        raise RuntimeError("Embedding response has no vector")
    print("Embedding dimensions:", len(embeddings["vectors"][0]), flush=True)
    scores = request(base, "/models/rerank", {"query": "What is a rifle?", "documents": ["A rifle is a type of firearm.", "Apples grow on trees."]})
    if len(scores["results"]) != 2:
        raise RuntimeError("Reranker response does not contain two scores")
    print("Reranker:", scores["results"], flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, IndexError, RuntimeError, urllib.error.URLError) as error:
        raise SystemExit(f"Model smoke test failed: {error}") from error
