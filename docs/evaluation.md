# Threshold evaluation

Source: synthetic controlled embeddings (`--synthetic`); replace with real consented event photos.

Photos used: 20 (5 people). Pairs: 190 (30 same, 160 different).

Mean similarity same-person: **0.511**; different-person: **0.004**.

| threshold | precision | recall | F1 |
|---|---|---|---|
| 0.20 | 1.000 | 1.000 | 1.000 |
| 0.25 | 1.000 | 1.000 | 1.000 |
| 0.30 | 1.000 | 1.000 | 1.000 |
| 0.35 | 1.000 | 0.900 | 0.947 |
| 0.40 | 1.000 | 0.767 | 0.868 |
| 0.45 | 1.000 | 0.667 | 0.800 |
| 0.50 | 1.000 | 0.533 | 0.696 |
| 0.55 | 1.000 | 0.333 | 0.500 |
| 0.60 | 1.000 | 0.200 | 0.333 |
| 0.65 | 1.000 | 0.167 | 0.286 |
| 0.70 | 1.000 | 0.167 | 0.286 |

**Recommended MATCH_THRESHOLD: 0.20** (best F1 1.000). Recalibrate on real consented event photos before production use.
