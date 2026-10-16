# Bulk2Space: supplied molecular information, allocation and conservation

2026-10-17. Finite v005 primary Methods/code audit. All earlier packets stay
frozen. No datasets, weights, model imports, fits or server jobs were used.

## Finding and source identity

Bulk2Space is a substantive reconstruction control: it uses bulk RNA, annotated
single-cell RNA and a spatial RNA reference to generate cell-like profiles and
place them in reference space. Its inspected implementation does **not** sample
a spatial count law satisfying specified gene/program totals exactly. Estimated
cell-type quotas, reference-expression reconstruction and molecular mass
conservation are distinct objects. A useful improvement of this established
route remains eligible; its extra information must be matched explicitly.

The original is Liao et al., [*De novo analysis of bulk RNA-seq data at spatially
resolved single-cell resolution*](https://www.nature.com/articles/s41467-022-34271-z),
Nature Communications13:6498,2022-10-30, DOI10.1038/s41467-022-34271-z,
PMC9618574. The19-page publisher PDF and complete JATS were acquired and fully
extracted. Methods, relevant design/application passages and official source were
read; original PDFpp2,11,12 were visually checked for Figure1 and Eqs1–7. The
article is CC-BY4.0. A bounded title/DOI correction check identified no separately
verified correction; no exhaustive lineage-completeness claim follows.

Official [ZJUFanLab/bulk2space](https://github.com/ZJUFanLab/bulk2space) main is
pinned at `a956f7514206ec80eb5b7a3125455fe970ba0190`,2023-03-22. README calls
the packagev1.0.0; source files, handbook, commit/tree and GPL-3.0 license are
hashed in the acquisition ledger. No executable author code was imported.

## What the original algorithm actually conditions on

The handbook and `utils.py`8–34 require five CSVs: a normalized bulk expression
column; normalized scRNA expression; cell-type labels; normalized spatial RNA
expression; and reference spot/cell coordinates. The public core has no H&E
encoder or image input. “Image-based” mapping means molecular imaging such as
MERFISH, not H&E-only expression prediction. PDAC histomorphology is associated
with a spatial RNA reference, not a substitute for that molecular input
(JATS`Sec43`; PDFp14).

Generation uses the bulk/scRNA gene intersection (`utils.py`28–31); two program
totals are not equivalent to the original full-gene bulk input.

Step1 first solves reference-based expression deconvolution. With reference
cell-type means B and bulk vector x, Eqs1–2 motivate minimizing reconstruction
error. Actual `utils.py`40–96 selects reference markers, computes nonnegative
least squares, normalizes its coefficients to proportions p, then sets

    n_c = round(p_c * N_reference_cells * ratio_num).

This operates on one bulk column per invocation. The inferred n_c are chosen
synthetic population sizes, not measured cell counts. Rounding can change their
sum; coefficient normalization also does not make Bp=x an exact identity.

The VAE learns reference-cell profiles: reconstruction MSE plus4×KL in
`vae.py`77–128, corresponding to the β-VAE discussion in Eqs3–7. Bulk x is not
an additional per-generated-cell likelihood or exact reconstruction constraint.
Generation reconstructs/noises reference cells while decrementing type quotas
(`vae.py`139–209), rather than conditioning each cell's full expression on the
bulk vector. Nonnegative ReLU outputs are continuous expression values. The
quota controller targets integer cell numbers; this is not a count emission law
or an equality for gene/program sums. Generation has a finite loop bound, so
quota intent should not be presented as an independently verified output invariant.

Step2 differs by reference technology:

- **Spot RNA:** synthetic training spots sum randomly chosen generated-cell
  profiles; those exceeding a total threshold are rescaled (`map_utils.py`15–53).
  Positive/negative cell–spot pairs train a cascade-forest recommendation score
  from cell expression, spot expression and their difference(56–129). Actual
  reference-spot RNA is deconvolved again by NNLS(348–386). A global score sort
  then greedily fills rounded type quotas, with an upper bound k cells per spot
  (242–306). The default allows a generated cell to be reused across spots;
  rounding or limited eligible cells can underfill a spot. There is no exact
  aggregate gene-expression constraint. Subspot coordinates are random offsets
  within a radius derived from neighboring reference coordinates(320–344), not
  recovered cell positions.
- **Molecular-imaging RNA:** shared genes undergo empirical-Bayes alignment;
  each reference cell receives the mean full expression of10nearest generated
  cells (`bulk2space.py`163–220). This is an imputed point map, not a joint
  posterior draw or exact conservation of the supplied targeted gene values.

## Units, dependence and supported queries

JATS`Sec16`/PDFp11 specifies Seurat LogNormalize for scRNA/spatial references;
MERFISH is divided by cell volume and scaled1000. The handbook requests already
normalized bulk/reference inputs. The Python loader itself does not recover raw
UMIs or establish a common absolute molecular scale. A sum of log-normalized
profiles is not a raw molecule total.

| Quantity | What is constrained |
|---|---|
| Bulk expression | Approximate NNLS reference-mixture fit; normalized proportions thereafter |
| Generated type numbers / spot occupancy | Rounded synthetic quotas and greedy caps; possible reuse/underfill |
| Gene or program totals | No inspected exact equality per sample, region or draw |

VAE draws, shared finite reference cells, global greedy competition and optional
reuse caps can create computational dependence. They do not define a calibrated
conditional spatial law given H&E and specified margins. Mapping uses neither a
learned adjacency interaction nor H&E-dependent molecular allocation. Repeating
generation/mapping yields algorithmic variability; the source supplies no
analytical cross-support moments or proof that those repetitions represent the
requested conditional biological distribution. Averaging generated cells or
nearest-neighbor profiles is a point readout, distinct from averaging a nonlinear
spatial query over complete draws.

The code's pair scoring materializes N_generated×N_spot scores and globally
sorts them: O(N_generated N_spot) storage and sorting at that scale. Pair features
also depend on the retained gene count. VAE fitting and forest construction add
reference/training costs. The paper documents8GB and dual2080Ti workstations
(PDFp11), not a matched runtime guarantee for our native query. No timing claim
or implementation validity follows from this static audit. One material
paper/code boundary is retained: `vae.py`49 uses a different noise expression
from its standard reparameterization in `get_hidden`57. A repaired sampler would
be an explicitly versioned adaptation, not the unchanged pinned implementation.

## Strong controls and a remaining falsifiable change

The faithful comparator receives the same bulk, scRNA/type labels and spatial
RNA reference as Bulk2Space and reports a reference-conditioned normalized map.
If the spatial reference is the target patient's ST matrix, that is rich target
molecular input. If it is external, its coordinates/expression define reference
space; they do not establish the target patient's H&E geometry. Giving this full
matrix to one method while describing its budget as two program totals is unfair.

For the proposed H+C+**explicitly supplied** totals contract, a strong transparent
adaptation is a frozen reference/mean allocator: derive positive allocation
weights from the same legal reference and training information, normalize them
within the declared support, and allocate each supplied integer program total
with a multinomial law. Every draw then respects that total by construction.
An H-assisted weight model is a separate matched control; reference-only weights
test whether H contributes. Disjoint program margins are the simplest case;
overlapping programs/partial margins require explicit feasible joint constraints,
not independent allocations credited with automatic coherence. This is an
established conditional-count baseline, not a new contribution attributed to
Bulk2Space. Compare it with constrained point allocation, the strongest
same-information helper and the proposed dependent conditional allocator.

A testable increment would be lower prespecified native spatial-query risk or
better query probabilities after matching totals, reference, support, gene
coverage and compute—not merely exact normalization or a generated cell map.
For the hub's current sparse-query priority, any Bulk2Space-inspired map is a
helper whose reference/molecular inputs and cost remain explicit; its role must
be separated from the sampling/correction procedure audited elsewhere. This
packet does not duplicate that inference theory or reinterpret the failed helper
pilot.

Full-ST-derived totals are **oracle aggregate inputs**, even when only two
program sums are passed onward. They are not evidence of two cheap measurements.
H-only dimensionless composition prediction would be a different future target.
No scientific gain, physical measurement saving or new mainline is established
by this source audit.
