# B10: computational transfer and nearest-neighbor boundary

**Search scope (2026-09-23).** This batch used two keyword queries and six direct reads, with no additional full-text cache. It is neither a field-wide update nor a saturated search. The structured record is `search_b10_root.jsonl`.

| Source and original problem | Conditions and method | Correspondence to our problem | Supported conclusion |
|---|---|---|---|
| Meng, Gómez, and Mazumder, arXiv:2604.11584 | Penalized least-trimmed-squares regression; low-dimensional hyperplane partitioning combined with optimization | Our restricted problem fixes an error count, uses one-sided squared costs and regularized shared perturbations, and reuses the same attack object for calibration and release | Partition enumeration is an existing computational idea. Adapting it to this task does not, by itself, establish a novel method. |

The evidence is the [official v1 text, §§1 and 2.2](https://arxiv.org/html/2604.11584v1). [Current metadata](https://arxiv.org/abs/2604.11584) show that v2 was updated on 2026-04-14. This batch read local portions of the v1 full text and the v2 abstract. Changes in the v2 full text, source code, and performance were not checked.

Another search candidate, [Zuo, arXiv:2203.10387](https://arxiv.org/abs/2203.10387), was withdrawn by its author; the official notice cites substantial technical flaws. It remains in the exclusion record only. We do not use its theorem or algorithm as support.

**Project-specific derivation requiring further examination.** If the original matrix truly has one shared column, mutually exclusive local columns, and equally weighted queries, the strict threshold on the number of errors reduces to selecting the `k` smallest one-sided costs. Activation and ordering intersections partition the real line, and the quadratic minimum can be computed exactly within each interval. This structure must be checked on the original matrix; deleting cross residuals cannot be used to manufacture it. The heteroscedastic and calibration-leaf counterexamples serve as arithmetic checks. We have not established how often the structure occurs in real data, whether it supports patient-level use, whether it scales to whole slides, or whether it improves on a mature solver. Conditional elimination, sorting, and partitioning are not standalone novelty claims.
