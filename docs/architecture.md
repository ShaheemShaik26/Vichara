# Architecture

VICHARA uses a React frontend, FastAPI application services, SQLAlchemy persistence, BM25 retrieval, optional FAISS/SentenceTransformer indexing, and checkpoint-based prediction.

The development database defaults to SQLite. PostgreSQL is the supported production database.

No result is fabricated: if an ILDC checkpoint or legal source corpus is missing, APIs return explicit unavailable or unverified states.
