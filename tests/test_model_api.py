import unittest
from unittest.mock import patch

import httpx

from server import model_api


class FakeVectors:
    def tolist(self):
        return [[0.1, 0.2]]


class FakeEmbedding:
    def __init__(self):
        self.options = None

    def encode(self, inputs, **options):
        self.options = options
        return FakeVectors()


class FakeReranker:
    def predict(self, pairs, **options):
        return [0.1, 0.9]


class ModelApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        model_api.app.state.embedding = FakeEmbedding()
        model_api.app.state.reranker = FakeReranker()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=model_api.app), base_url="http://test")

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_embeddings_and_reranking(self):
        response = await self.client.post("/models/embeddings", json={"input": ["rifle"], "kind": "query"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["vectors"], [[0.1, 0.2]])
        self.assertEqual(model_api.app.state.embedding.options["prompt_name"], "query")
        response = await self.client.post("/models/rerank", json={"query": "rifle", "documents": ["a", "b"]})
        self.assertEqual(response.json()["results"][0]["index"], 1)

    async def test_health_reports_unavailable_backend(self):
        async def unavailable(url):
            return False

        with patch.object(model_api, "backend_ready", unavailable):
            response = await self.client.get("/health")
        self.assertEqual(response.status_code, 503)
        self.assertFalse(response.json()["detail"]["judge"])

    async def test_chat_rejects_unknown_role(self):
        response = await self.client.post("/models/chat", json={"model": "other", "messages": [{"role": "user", "content": "Hi"}]})
        self.assertEqual(response.status_code, 422)

    async def test_chat_forwards_to_the_selected_backend(self):
        requests = []

        def backend(request):
            requests.append(request)
            return httpx.Response(200, json={"choices": [{"message": {"content": "Ready"}}]})

        original_client = httpx.AsyncClient

        def client_factory(**kwargs):
            kwargs.pop("trust_env", None)
            return original_client(transport=httpx.MockTransport(backend), **kwargs)

        with patch.object(model_api.httpx, "AsyncClient", client_factory):
            response = await self.client.post("/models/chat", json={"model": "answer", "messages": [{"role": "user", "content": "Hi"}]})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(requests[0].url.port, 8101)
        self.assertIn(b'"enable_thinking":false', requests[0].content)


if __name__ == "__main__":
    unittest.main()
