# Known Limitations

- The repository does not bundle ILDC or legal judgments.
- No trained prediction checkpoint is included.
- The current BM25 fallback searches uploaded document chunks.
- Dense embeddings and cross-encoder reranking require model downloads and must be configured.
- OCR fallback is reported, not yet a Tesseract/PaddleOCR implementation.
- LLM explanation generation is deterministic and unavailable until a configured structured generator is integrated.
- PostgreSQL requires Docker or a separately configured server.
