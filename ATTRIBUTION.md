# Attribution and integration context

This module was developed for Heyi Li's retrieval responsibility in the
MIT 6.5940 conversational-memory project.

The integration base is Zeno Chen's streaming backend:
https://github.com/zenochen/reliable-conversational-memory

| Files | Origin and treatment |
|---|---|
| `streaming_backend/records.py` | Shared Message/EvidenceRecord/RetrievalRequest/answer contracts, copied unchanged from Zeno's supplied snapshot |
| `streaming_backend/adapter.py` | Zeno's ChatAdapter/MockAdapter, copied unchanged as an integration reference and reset test fixture |
| `streaming_backend/__init__.py` | Shared record exports retained; introductory text adapted for this distribution |
| `streaming_backend/archive.py`, `embeddings.py`, `bm25.py`, `fusion.py`, `retrieval.py` | Heyi's archive, chunking, embedding and candidate-retrieval implementation |
| Retrieval tests, demos and handoff | Added for the retrieval module |

The Python namespace `streaming_backend` is retained so the five retrieval
implementation files can be integrated with Zeno's backend without import-path
changes. The answering-model backend, KV cache, profiling outputs and original
full-model CLI scripts are not bundled in this module repository. The handoff
also describes their external interfaces to support team integration.

Keep this repository private for team sharing, matching the supplied upstream.
No new open-source license is assigned to the copied shared code.
