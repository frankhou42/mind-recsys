from fastapi.testclient import TestClient

from mind_recsys.api import create_app


class FakeEngine:
    def recommend(self, history, k):
        return {
            "recommendations": [{"news_id": "N1", "title": "title", "category": "news", "score": 1.0}],
            "latency_ms": {"user_encoding": 0.1, "ann_retrieval": 0.1, "reranking": 0.1, "total": 0.3},
            "cache_hit": False,
            "candidate_count": 1,
        }


def test_health_and_recommendation_contract():
    with TestClient(create_app(FakeEngine())) as client:
        assert client.get("/health").json() == {"status": "ok", "model_ready": True}
        response = client.post("/v1/recommend", json={"history": ["N1"], "k": 1})
        assert response.status_code == 200
        assert response.json()["recommendations"][0]["news_id"] == "N1"

