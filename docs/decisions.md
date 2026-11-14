# Before Initialization
1. Language of Choice: Python (cpp was considered for llama.cpp -> deferred)
2. Model of Choice: EmbeddingGemma2 - Multimodal (Harrier and Qwen3 were considered, they outperform in text but lack multimodal)
3. Platform Support: Windows First, Linux After

# First Build
4. Interface: a hotkey popup (Alt+Space) with a tray icon and a background indexer, all in one process. PySide6 for the UI.
5. Scope: every fixed drive, with a classifier deciding what is worth indexing instead of asking the user to pick folders. Rules are deterministic (folder names, marker files, mix of file types, `.gitignore`), so every decision can be explained by `bws why <path>`. A model-based classifier was tested and rejected (see 15); on the development machine the rules reduced 3 TB to about 240k files in a 56 second scan.
6. Search is hybrid: filename (SQLite FTS5 trigram), words inside documents (FTS5), and meaning (embeddings), merged per file. An exact filename match always ranks first.
7. Storage: one SQLite database. Embeddings are stored as float16 blobs next to their chunks and loaded into a single in-memory matrix that is searched by brute force. No vector database: exact search over a few hundred thousand vectors takes milliseconds, and keeping vectors in the same transaction as the file list means they cannot drift apart.
8. Embeddings are truncated from 768 to 256 dimensions (Matryoshka). The model card reports near-lossless quality at 256 and a clear drop at 128.
9. Two model instances: a text-only one (270M parameters) stays loaded for queries, and the full multimodal one is loaded only while there is indexing to do, then unloaded to free the GPU.
10. Semantic scores are never used raw. This model's cosine similarities sit in a narrow band (roughly 0.55 to 0.80) that shifts with the query, the modality and the item. Each score is first corrected for "hub" items (an item's similarity to the average of 32 unrelated background queries is subtracted), then expressed in standard deviations above the bulk of its modality, with the bulk estimated from the lower tail only. A first version used the plain mean and standard deviation and failed on good queries: when many items matched ("two people talking in an office" across 30 episodes of one show) the mean rose and nothing stood out.
11. Images are embedded at 140 visual tokens by default (`image_detail: balanced`). Measured on an RTX 3070: 17 images/s versus 8 images/s at the model's default of 280, with embeddings 0.97 cosine-similar to the full-detail ones.
12. Cloud-streaming drives (Google Drive's virtual volume) are listed by name only by default, because reading a file there downloads it. OneDrive placeholder files are treated the same way.
13. Long media is sampled, not embedded whole: audio as up to six 30-second windows, video as keyframes grouped into up to 24 timestamped segments.
14. Worker threads are not put into Windows background-priority mode. A low-priority thread holding Python's GIL can stall the UI thread; the whole process runs at below-normal priority instead.

# Decision Model Evaluation
15. Tested whether a local "System One" decision model (an open equivalent of TypeSafe's hosted Jev) classifies folders better than the rules. Two were tried zero-shot on 106 real folders (70 the rules keep, 36 they skip), given each folder's path, subfolders, file names and file-type counts: Laya (421M, ModernBERT) and the 0.8B vega reader that ships with it.
    - Laya agreed with the rules on 65 of 106, vega on 72 of 106. Vega's average confidence was 0.40 across four options, close to guessing.
    - The disagreements were mostly model errors on easy cases: `node_modules` and `__pycache__` called "project", a game install called "project", folders of JPEGs and lecture videos called "software".
    - Not adopted. These models are trained on text triage (tickets, emails, invoices); a folder listing is far from that, and a wrong skip silently hides someone's files. Loading one also costs 1 to 2 GB of memory next to the embedding model.
    - The evaluation itself was worth doing: reading the disagreements exposed a rule bug (folders with a `.nomedia` file, which is how WhatsApp marks its media folders, were being skipped), now fixed.
    - What would change this decision: a model fine-tuned on labelled folder listings from many machines. The harness is cheap to rebuild if one appears.
