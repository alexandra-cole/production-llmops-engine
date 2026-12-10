### Week 10 Hands-On Assignment Submission

* **Student Name:** Alexandra Cole
* **GitHub Repository URL:** https://github.com/alexandra-cole/production-llmops-engine
* **Live Deployment URL:** https://[your-app-subdomain].up.railway.app
* **Observability Dashboard URL (Public/Shared Link or Screenshot in Repo):** https://cloud.langfuse.com/project/... (public trace link) · screenshots in `docs/images/`
* **YouTube Video Link:** https://youtu.be/[your-video-id] (Duration: MM:SS)
* **Observability Platform Used:** Langfuse Cloud (OpenTelemetry-based Python SDK)
* **Semantic Cache Vector Engine:** Redis (RediSearch with HNSW / Cosine Similarity), all-MiniLM-L6-v2 embeddings (384-d, FLOAT32)
* **Cloud Infrastructure Provider:** Railway (API from Dockerfile + `redis/redis-stack-server` with volume, private networking)
* **Empirical Cache Threshold:** Cosine Similarity >= 0.95 (Distance <= 0.05)
