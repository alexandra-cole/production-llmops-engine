### Week 10 Hands-On Assignment Submission

* **Student Name:** Alexandra Cole
* **GitHub Repository URL:** https://github.com/alexandra-cole/production-llmops-engine
* **Live Deployment URL:** https://production-llmops-engine-production-4625745a.up.railway.app
* **Observability Dashboard URL (Public/Shared Link or Screenshot in Repo):** https://us.cloud.langfuse.com/project/cmxi46txt03yxad0kciwnj8we/traces/bce083f905d6b6a42053b9909b8b418d
* **YouTube Video Link:** https://youtu.be/[your-video-id] (Duration: MM:SS)
* **Observability Platform Used:** Langfuse Cloud, US region (OpenTelemetry-based Python SDK)
* **Semantic Cache Vector Engine:** Redis (RediSearch with HNSW / Cosine Similarity), all-MiniLM-L6-v2 embeddings (384-d, FLOAT32)
* **Cloud Infrastructure Provider:** Railway (API from Dockerfile + `redis/redis-stack-server` with volume, private networking)
* **Empirical Cache Threshold:** Cosine Similarity >= 0.95 (Distance <= 0.05)
