# HESpotEx: comparator strength and achieved increments

2026-10-17; D217; source audit only; **COMPLETE_STOPPED**. One study lineage.
Frozen v009 is unchanged. This record calibrates reported increments; it neither
sets our comparator nor claims our scientific success.

**Identity/access.** Yin et al., *HESpotEx: a dual-stream deep learning framework
for spot-level gene expression prediction from histological images*, Nature
Computational Science 6(8),842-855, DOI
[10.1038/s43588-026-00992-0](https://doi.org/10.1038/s43588-026-00992-0), online
2026-05-15. Crossref and official GitHub main were verified live on 2026-10-17.
Code remains `c3964aac60de9332c5cb2c7582829f2ba983fae5`. Main text/Methods are
inaccessible: web redirects to Nature identity control; direct GET returns a
3038-byte HTML access page, not full text. Numerical evidence is the original
[supplement](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs43588-026-00992-0/MediaObjects/43588_2026_992_MOESM1_ESM.pdf),
reused from the hash-pinned ignored cache. Notes1-3,5-7,10 and relevant captions
were read; PDF pages5-6 and11-12 were rendered and visually checked this slice.
No numbers were extracted from search snippets or estimated from plot heights.

**Task/information.** Standard HESpotEx predicts normalized spot expression from
H&E crops, coordinates/neighbour adjacency and an image-derived nuclei factor.
Training additionally uses paired ST expression and a fitted RNA graph teacher;
standard deployment needs no target RNA or scRNA reference. Pinned implementation
normalizes retained-panel counts to1e6 then uses natural `log1p`; its target is
therefore distinct from native captured counts. Quilt is frozen, with learned
molecular alignment and expression decoder. Optional scRNA matching is a different
information budget and is excluded from the standard comparison. Paper-specific
evaluation scaling/aggregation cannot be completely reconstructed without main
Methods; all MSE below remains the paper's normalized-expression MSE.

**External comparators.** Supplementary Figs1-2 show seven relevant published
methods: OmiCLIP, THItoGene, IGI-DL, TCGN, Hist2ST, mclSTExp and BLEEP. They span
embedding/retrieval and spatial neural predictors, so this is not evidence that
the paper used only elementary weak controls. The supplement names the best
reported alternative separately for each metric. Note6 explicitly says ncISD
comparators were retrained on those training samples. Identical backbones,
pretraining, tuning opportunity, stopping and compute are not established by the
accessible supplement. No claim that these are the strongest methods in the whole
2026 literature is supported.

Numbers are published rounded means; percentages are this audit's arithmetic.
For PCC, gain=`100*(A-B)/B`; for KL/MSE, reduction=`100*(B-A)/B`, where A=HESpotEx
and B=the named best alternative. Each cell gives `A vs B (comparator); gain%`.
Negative reduction retains an adverse result. [Supplement Notes1,6; Figs1-2,10-11.](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs43588-026-00992-0/MediaObjects/43588_2026_992_MOESM1_ESM.pdf)

| Dataset | PCC increase | MSE reduction | KL reduction |
|---|---|---|---|
| HER2+ | .322 vs .251 (THItoGene);28.29% | .190 vs .184 (TCGN);**-3.26%** |1.321 vs1.497 (OmiCLIP);11.76% |
| cSCC | .239 vs .188 (IGI-DL);27.13% | .213 vs .218 (mclSTExp);2.29% |1.617 vs1.696 (OmiCLIP);4.66% |
| AD | .427 vs .385 (OmiCLIP);10.91% | .078 vs .195 (mclSTExp);60.00% |1.71 vs2.28 (OmiCLIP);25.00% |
| LP | .307 vs .263 (OmiCLIP);16.73% | .085 vs .172 (mclSTExp);50.58% |2.28 vs2.70 (OmiCLIP);15.56% |
| Psoriasis | .305 vs .261 (OmiCLIP);16.86% | .080 vs .181 (mclSTExp);55.80% |2.34 vs2.72 (OmiCLIP);13.97% |

The absolute PCC increases are .071,.051,.042,.044,.044; MSE changes A-B are
+.006,-.005,-.117,-.087,-.101. Note1's closing claim of lowest MSE in both cancer
datasets conflicts with HER2+ operands. Note6 reports KL reductions33%,18%,16%;
the printed values instead yield25.00%,15.56%,13.97% with the comparator denominator
(the stated percentages approximately use HESpotEx's denominator). Preserve both
the operands and the discrepancy.

**Aggregation/independence.** HER2+:24 sections/2759 genes; cSCC:12 sections/1971
genes. Figures display section prefixes B,C,D,G,H and P2,P5,P9,P10, respectively;
these are labels, not independently audited patient counts. AD has9 lesional+9
nonlesional samples/2698 genes; LP13+10/5457; psoriasis12+6/5344. Note6 uses
leave-one-out by sample, not established patient-held-out inference; lesional and
nonlesional donor pairing remains unresolved. Boxplot n denotes genes. The exact
weighting of genes, sections and donors in reported means is unresolved. No
paper-wide patient/source-equal mean effect or patient-level uncertainty follows.

**Different endpoint.** Supplement Note7 reports prediction-to-bulk PCC .498 vs
.088 (OmiCLIP), absolute+.410, across1042 TCGA-BRCA samples, and .526 vs .101,
absolute+.425, in169 HER2+ samples. This endpoint cannot replace spot-expression
validation. Note10's16 spatial subdivisions of one Visium-HD slide are not16
independent patients; no exact aggregate numbers were extracted from its plots.

**Implementation/compute/adverse evidence.** The supplied tutorial fits RNA
preprocessing/teacher before section LOO and `train.py` selects by test PCC.
These pinned public paths need repair for a prospective comparator; publication
use of these exact paths is unestablished, so they do not invalidate the entire
paper. README's15h on A10080GB for10 samples/42212 spots and approximately1h
Cellpose preprocessing for a20000x20000 image are author examples, not matched
baseline timings. Include teacher fitting, image extraction, segmentation,
decoder fitting and selection in cost. No complete matched-compute attribution
or quantitative main ablation was accessible. Note3 retains poor prediction of
genes in void regions and uniformly low-expression genes; Note5's extra-scRNA
variants underperform standard HER2+ and lower cSCC PCC despite slightly better
MSE.

**Numerical success criterion.** No prespecified minimum improvement percentage
was found in the accessible supplement/preview/README. The reported28%,27%,60%,
etc. are achieved comparisons, not a declared universal publication threshold.
Main-text inaccessibility prevents claiming the complete article contains none.
The useful lesson is that substantial normalized-MSE gains can coexist with
modest PCC and adverse cancer MSE, even against named field competitors. Our
D217 mean target near30%, strictly>20% minimum, remains a separate prospective
choice; this audit adds no3-of4 rule or strongest-internal-control success veto.

Exact source URLs, cache/code pins, arithmetic and unresolved fields are in the
paired `literature/.../papers/hespotex.json`. No scientific data, biological
pixels, features, weights, author-code import/execution, fitting, tests, config,
server, canonical/index/Git writes or contact occurred. All owned writes and
processes STOPPED; no child agents.
