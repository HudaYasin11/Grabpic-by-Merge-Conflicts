# Limitations of face matching in GrabPic

- **Probabilistic, not identification.** Results are *likely matches* with a similarity score. A high score is not proof of identity; a miss does not prove absence.
- **Accuracy drops** with masks, sunglasses, caps, motion blur, extreme angles, long distance (small faces), low light and heavy compression. Marathon photos hit most of these. Faces below `MIN_FACE_PX` or `MIN_DET_SCORE` are rejected for selfies and skipped at ingest.
- **Demographic bias.** Face-recognition models can have uneven error rates across skin tone, gender and age. We did not run a bias audit; evaluate on your own sample (`make evaluate`) before relying on results, and report per-group errors in production.
- **Consent.** Only a consented sample dataset may be used. No real people's photos are committed to this repo.
- **Biometric data.** Embeddings are biometric. This prototype stores them unencrypted. Production would need encryption at rest, retention limits, explicit opt-in, access control and audit logs.
- **Selfie is never stored.** It is processed in memory per request. `DELETE /faces/{id}` removes a face record and its mappings (deleting the photo itself is out of scope).
- **Clustering is best-effort.** Incremental clustering is greedy and order-dependent; it can merge look-alikes or split one person across identities (e.g. with/without sunglasses). Search groups by identity, so such errors surface as extra or missing photos. Two faces in the same photo are assumed to be different people at ingest; `/cluster/rebuild` does not enforce this.
- **Approximate search.** HNSW is approximate; at hackathon scale an exact scan would also be fine.
- **Thresholds are provisional.** Defaults (match 0.40, cluster 0.50) were not tuned on event data. Calibrate with `scripts/evaluate.py`; small samples give noisy estimates.
- **Detection gaps.** Faces missed by the detector can never match. Very large images are processed at a fixed detector input size (`DET_SIZE`).
- **Multiple faces in a selfie.** Only the largest face is searched; the response flags this.
- **Not verified here:** the end-to-end run used the real model on a single public sample portrait (plus unit tests with a fake engine); accuracy on real event photos was not measured.
