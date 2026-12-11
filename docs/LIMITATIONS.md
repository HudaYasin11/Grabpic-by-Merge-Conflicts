# Limitations of face matching in GrabPic

- **Probabilistic, not identification.** Results are *likely matches* with a similarity score. A high score is not proof of identity; a miss does not prove absence.
- **Accuracy drops** with masks, sunglasses, caps, motion blur, extreme angles, long distance (small faces), low light and heavy compression. Marathon photos hit most of these. Faces below `MIN_FACE_PX` or `MIN_DET_SCORE` are rejected for selfies and skipped at ingest.
- **Demographic bias.** Face-recognition models can have uneven error rates across skin tone, gender and age. We did not run a bias audit; evaluate on your own sample (`make evaluate`) before relying on results, and report per-group errors in production.
- **Consent.** Only a consented sample dataset may be used. No real people's photos are committed to this repo.
- **Biometric data.** When `EMBEDDING_KEY` is configured, searchable vectors are protected with a keyed orthogonal projection and raw embeddings are encrypted in `embedding_enc`; leave `EMBEDDING_KEY` empty only in local dev/testing. Production deployments should also enforce TLS, retention limits, explicit opt-in, and audit logs.
- **Selfie is never stored.** It is processed in memory per request. `DELETE /faces/{id}` removes a face record and its mappings (deleting the photo itself is out of scope).
- **Clustering is best-effort.** Incremental clustering is greedy and order-dependent; it can merge look-alikes or split one person across identities (e.g. with/without sunglasses). `/cluster/rebuild` runs global constrained clustering within an event and enforces that two faces in the same photo never share an identity.
- **Approximate search.** HNSW is approximate; filtered `event_id` HNSW queries on very skewed multi-tenant tables can return fewer than `top_k` candidates unless `hnsw.iterative_scan` or per-event partitions are used at scale.
- **Thresholds are provisional.** Defaults (match 0.40, cluster 0.50) were validated only on synthetic vectors in `docs/evaluation.md`; calibrate with `scripts/evaluate.py` on real consented event data before production.
- **Detection gaps.** Faces missed by the detector can never match. Very large images are processed at a fixed detector input size (`DET_SIZE`).
- **Multiple faces in a selfie.** Only the largest face is searched; the response flags this.
- **Not verified here:** real event-photo accuracy has not been measured yet because no real photos are committed to the repository.
