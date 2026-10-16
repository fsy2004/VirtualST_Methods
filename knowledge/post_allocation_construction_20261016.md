# Projective count learning from mixed-resolution observation frontiers

2026-10-16. One next estimator and its concrete public-data entry packet.
This delegate owns only this note and
`literature/teaching_iteration_20261016/post_allocation_sources.jsonl`.
Earlier pinned construction/source records remain unchanged. No scientific array,
fit, large payload, installation or server job was acquired or executed here.
Requested key-reasoning route: gpt-6-astra/ultra; runtime independently unattested.

**Latest user steering supersedes the acquisition order:** first run the smallest
informative method test. The 21.905GB public acquisition proposal below is deferred;
no large download was authorized. Root is preparing a new finite discriminator
using existing cached HER2ST native counts and deterministic computational
aggregates. `knowledge/minimal_projective_test_20261016.md` records its precise
common-checkpoint comparison; root owns the actual protocol/configuration.
The public-resource section remains a verified future option, not an active queue.

## Decision from the actual allocation result

**Develop an H&E-only count field that learns from observations at several
resolutions, while preventing coarse-only learning from changing unsupported
fine conditional allocations.** Use actual public native 8-um labels to learn
fine structure. Use coarser observations to improve the masses and split
functions they observe. The proposed useful increment is paired-data efficiency
at a measured fine support, not another total-head adjustment on the eight
repeatedly used HER2ST cases.

Root reports the allocation run COMPLETE: 16 prediction fields before truth,
2 fits/160 updates, 55.7503651 seconds and 639512576 bytes sampled peak RSS.
Tree/flat primary deviances are 0.650151349536/0.651220709303 versus frozen raw
0.717388675413 and constant 0.787603826649. Tree beats raw by 9.3725% in aggregate
but improves only E1/F1; G2/H1 worsen. The tree/flat increment is 0.1642%, with
three of four source directions favorable. Both new models have 118456 parameters
versus raw 60830. The constant still wins both squared-error averages.

The decomposition is more informative than the aggregate improvement. Tree
reduces the allocation component slightly in all four sources, while its large
E1 improvement mostly changes observed gene mass: 0.800180817 to 0.375014843;
E1 allocation changes 0.379744649 to 0.368029647. Conversely G2/H1 mass errors
increase. These are received root results, not a new numerical intake by this
delegate. They do not prove capture caused the error or establish a useful
tree-specific advantage. Do not rescue K, steps or blends, or expand that reused
benchmark. The public fine-support capability is a new hypothesis.

## Changed object and established foundations

The earlier mass-shape design, new allocation mean, native-support gamma-Cox
proposal and D-INVERSE remain prior project work. Simple positive field plus
support summation is already present in count/MIL approaches. The 2004
Kolaczyk-Nowak multiscale count factorization was read in the preceding task;
Law et al. (2018), Sections2-3.1, were reread from the cached original here.
Law's model aggregates positive individual mean parameters and already permits
new individual or bag predictions. These supply foundations, not new primitives.
[Law primary version](https://arxiv.org/abs/1805.08463),
[multiscale primary paper](https://nowak.ece.wisc.edu/msla.pdf).

The task change is **resolution-specific learning ownership**. The old allocation
network shares one trainable spatial encoder, scorer and gene coefficients across
scales. A coarse update can alter fine conditional predictions through those
shared parameters even when the observation has no fine allocation information.
The new field has separate trainable function blocks for declared physical bands,
uses a prefix-free observed frontier, and routes optimization only through its
strict ancestral bands. Protection concerns entire conditional functions on any
legal image, not a tangent-space projection at one fitting point.

D-INVERSE already warns that exact-null gradients vanish in ordinary aggregate
regression. That warning still applies: ordinary coarse loss on the *same fully
isolated tree model* already has no mathematical fine-block gradient. Merely
zeroing that gradient would be an alias. The actual comparison is with shared
representations or ordinary fine-intensity sum-MIL, in which the same parameters
control both resolved and unresolved structure. AdamW drift is an implementation
pitfall, not the scientific source of an improvement claim.

## 1. Canonical atoms, physical bands and the field

Fix a finite set of finest native atoms and one rooted geometric tree per case.
Each node represents the union of its descendant atoms. Each internal node v
has a declared band b(v), increasing strictly toward finer internal nodes.
Leaves have sentinel -1. Band definitions and their physical meaning must be
identical across cases. An arbitrary BFS partition does not establish physical
resolution. A future adapter can use an 8-um aligned quadtree with explicit
512-to-256-to-128-to-64-to-32-to-16-to-8-um split bands. The source prototype
accepts an explicit tree; it does not yet build that physical adapter.

Let n_v be the number of finest atoms under v, N=n_root, and phi_i the fitted,
fixed H-only dictionary. Pool phi directly over descendants. For each band b
use its own trainable scorer f_b and gene coefficients V_bg, independent of all
other bands. The implemented variant pools the fixed dictionary before scoring;
it does not reuse the old allocation encoder-before-pooling path.

```
log T_g = log N + baseline_g + root_head_alpha(mean_i phi_i)_g
z_vcg = log n_c + V_b(v),g^T f_b(v)(phi_bar_c, phi_bar_v,
                                    log(n_c/n_v), log(n_c/N))
log p_vcg = z_vcg-logsumexp_{a in children(v)} z_vag
log q_root,g = 0
log q_cg = log q_vg+log p_vcg
log M_vg = log T_g+log q_vg.
```

Each band owns its entire trainable scoring path and gene coefficients. The root
head is separate. Frozen features, fitted scaler, Fourier dictionary and their
producer identities may be shared, but cannot be refitted during adaptation.
Split inputs contain H/geometry, never a trainable ancestor state, predicted
parent mass or target RNA. Consequently M_v=sum_children M_c and the mean on any
union of finest atoms is the sum of its atom means. This is finite projectivity;
arbitrary continuous supports and unmeasured sub-8-um truth are outside the MVP.

## 2. Native aggregate supervision without duplicate molecules

An observation contains unique node IDs on a prefix-free frontier: no observed
node is an ancestor of another. The implementation uses a global antichain and
an arbitrary per-row/per-gene missing mask. It allows incomplete spatial coverage.
Each observed integer Y_vg counts the **full declared atom union** of node v.
An unobserved atom cannot be silently set to zero. A parent count and its own
child counts from the same realization are alternative resolutions, not extra
independent labels in one score.

For section s define the geometry-only denominator and raw score

```
D_s = sum_{(v,g) observed} n_v
L_s = sum_{(v,g) observed} [M_vg-Y_vg*log M_vg] / D_s
L = sum_sources 1/P sum_sections_in_source 1/C_p * L_s + R(parameters).
```

D_s must be positive for a supervised fitting case. Select observed entries
before arithmetic with missing placeholders. A completely absent gene gives no
evidence; a fitted gene requires some positive observed coverage somewhere.
This denominator is not the number of coarse rows. For a complete cut, coarsening
the same molecule realization leaves D_s and the root-total gradient scale
unchanged. Averaging coarse rows would increase that scale with bin area and
confound transfer with a changed observation weight. Different frontiers still
carry different information and do not have identical total losses.

The fitting constant is the exact optimum of this chosen weighted score. With
w_s=1/(P*C_p), define

```
r_g = [sum_s w_s * sum_observed_v Y_svg / D_s]
      / [sum_s w_s * sum_observed_v n_v / D_s].
baseline_g = log(max(r_g, declared_initialization_floor)).
```

The denominator must be positive. This initialization handles missing panels and
different observation sizes without pretending aggregate counts are atom counts.

For any fixed H, lawful observation pattern and true aggregate conditional mean
m_vg, expected excess score at M is

```
sum_observed [M_vg-m_vg-m_vg*log(M_vg/m_vg)] / D_s >= 0.
```

This needs finite means, not Poisson truth or independent atoms. It targets
observed aggregate means. It does not identify finer allocations within a
terminal observed node. If an independent-Poisson atom law is chosen, the same
formula is its exact frontier marginal likelihood up to constants; that optional
law and its joint calibration are not required claims of the estimator.

## 3. Exact scope of protected fine learning

For each actual observed frontier node, take its **strict** internal ancestors.
Their band union is A, the active set. The observed node's own split is not in
that path. Placeholder nodes with no observed gene do not activate bands. The
frontier score is independent of parameters in bands outside A. In isolated mode,
if those parameters and the fixed dictionary remain byte-identical, then

```
p_before(c | v,g,H) = p_after(c | v,g,H)
```

for every legal H and every inactive band. Thus for a frozen subtree rooted at u,
M_i/M_u is unchanged for all descendant leaves i. Absolute M_i can change with
ancestor mass M_u. Protection is not frozen absolute fine predictions, a claim
that the fine pattern is correct, or source-capture invariance.

The optimizer must enforce this statement. Set inactive parameters' gradients to
None before AdamW, or omit/freeze those parameters in the stage. A numeric zero
gradient is insufficient with momentum/weight decay. Do this even if a full-node
forward followed by frontier indexing produces zero gradients rather than None.
Record active bands, inactive parameter hashes and fixed-preprocessing identity.
The shared control described below does not have the global guarantee when its
common image path is active. A root-only frontier must also leave that path idle.

With mixed fine/coarse cases, fine observations can legitimately update fine
blocks. Coarse-only loss terms cannot directly update them in isolated mode.
Partial coverage may couple fine-loss gradients to ancestor masses across
iterations; therefore do not claim that arbitrary mixed training reproduces an
independent fine-only optimization trajectory. An explicit coarse-only stage
after a fine fit gives the exact conditional-function preservation statement.

## 4. Complete fitting and query computation

1. Bind case/source, assay, ordered gene panel, canonical atom IDs, tree hash,
   physical band definitions and fixed image producer. Fit dictionary/scaler
   inside the fitting boundary once; freeze them thereafter.
2. Initialize positive atom baseline, independent root and band modules. Nonzero
   gene coefficients with zero final split projection give a neutral allocation
   and a trainable first split gradient when counts supply a signal.
3. For each finite update, pool fixed features, compute split probabilities and
   node log masses, select the observed frontier, apply its geometry denominator
   and source/section weights, differentiate, clear every inactive-block gradient,
   then update. One fixed frontier per case prevents nested-label double counting.
4. Fine-only and additional coarse-only stages may use the same mathematical
   core. A stage changing fitting cases must update the exact fitted ancestry
   before sealing; it cannot silently reuse an earlier artifact identity.
5. Infer once on the complete canonical image/tree. Query ordered genes and
   canonical nodes by slicing the same field; query an atom union by summation.
   Never rebuild normalization from the requested ROI or observation frontier.
   No RNA, observed total, deconvolution or target labels enter inference.

Current source prototype `projective_field.py` supplies `CanonicalTree`,
`ProjectiveImageCase`, `FrontierCountObservation`, `ProjectiveFieldOptions` and
`ProjectiveField.fit/infer/query/predict/save/load`. Its `_optimize` is a stage
primitive with inactive-parameter handling. Public one-call adaptation to new
case ancestry is not separately claimed; the scientific runner must seal that
ancestry explicitly. Persist all band definitions, topology/geometry identity,
feature identity, scaler, root/band state, sharing mode and fitting ancestry.

For B bands, dictionary width F, hidden width H, program width K and G genes,
isolated parameter cost is O(B*(FH+HK+GK)) plus the root head. Evaluation uses
only the band belonging to each internal node, approximately O(V*(FH+HK+KG))
plus pooling/propagation, with V=O(N) on a bounded-degree tree. Dense outputs
still require O(NG). Source implementation and constructed checks are reported
separately by the owner; this note claims no real projective fit or efficacy.

## 5. The smallest useful new comparison

Use one assay and real measured native 8-um targets. A concrete first public
development setup is P1 with fine labels, P2 supplied to learners only as
64-um aggregates, and P5 held out for H&E-only native 8-um evaluation. All are
development donors. The final ROI/panel/protocol must be frozen before outcome
intake; this is a proposed finite slice, not an executed or frozen experiment.
Deliberately hiding P2 fine labels is a controlled coarsening experiment, not a
new coarse assay or demonstrated physical assay-cost saving.

The essential arms are the fine-only checkpoint; the isolated projective learner
using fine+coarse labels; and a conventional shared-parameter treatment using
the same features/labels/opportunity. Root authorized a concrete shared-path
control in the prototype: a common hidden layer of width B*H with per-band heads
and V, compared with independent width-H band scorers. Report actual capacity,
trainable opportunity and timing; equal width formulas do not prove identical
function classes or compute. Native count sum-MIL remains a strong direct
statistical comparator if that control explains the result.

Primary utility is held-donor native 8-um mean deviance, with 64-um aggregate
fidelity and within-64-um allocation error as the mechanism diagnostic. The
fine-only arm distinguishes information gain from merely adding a coarse loss.
Preserved conditional functions by themselves establish no accuracy: a bad fine
anchor remains bad. If the ordinary shared treatment matches or wins, or coarse
mass transfer worsens fine native error, the proposed protection has not earned
a useful increment. Do not add rank/schedule grids to these three donors. Three
donors, crops or repeated seeds do not establish broad patient generalization.

Unknown source gain remains unresolved. For Y means a_sg*m_ig, hidden a_sg cannot
be inferred from H without additional assumptions/anchors. Normalized within-node
means can cancel a common factor algebraically, but shared finite-model fitting
weights still change with counts. The initial study stays within Visium HD's
captured-count assay; cross-assay efficiency correction is not silently assumed.

## 6. Concrete acquisition and local execution packet

Live checks on 2026-10-16: all 21 selected file HEAD requests returned200; four
GEO metadata GETs returned200; three tiny scale JSONs were read (699 compressed
bytes total). No count/image/position payload was downloaded. Exact original
URLs, bytes, UTC receipts and selected metadata are in the companion JSONL.

| Donor/sample | Counts H5 | Full H&E `.btf.gz` | Positions `.parquet.gz` | Seven-file total |
|---|---:|---:|---:|---:|
| P1 / GSM8594567 | 122378546 | 7281199673 | 11000691 | 7416628668 |
| P2 / GSM8594568 | 297310187 | 5868215941 | 11030442 | 6178526424 |
| P5 / GSM8594569 | 239822835 | 8057130994 | 10807104 | 8309836747 |

Each seven-file set also includes alignment JSON, probe CSV, scale JSON and
low-resolution H&E. Total compressed payload is **21904991839 bytes**
(21.905 GB decimal). The smaller P2 entry is **6178526424 bytes**; its counts,
positions and four annotations total **310310483 bytes** before full H&E.
It is the preferred first acquisition/contract preflight under one explicit
bounded acquisition authorization. If P2's contract fails, stop before its full
H&E or the remaining donors. No download is authorized merely by this note.

The exact H&E URL pattern is the actual GEO-listed URL, not an inferred mirror:
`https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM8594nnn/GSM8594568/suppl/GSM8594568_P2CRC_tissue_image.btf.gz`
for P2, with P1/GSM8594567 and P5/GSM8594569 listed independently in the receipt.
[GEO series](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE280315)
links all five HD records; the two NAT records share P2/P5 donors and are excluded
from this three-cancer-section pilot. Primary Methods identify five study donors
but three spatial donors; do not substitute rehosted generic patient labels.

GEO explicitly describes filtered H5 UMI matrices and positions at 8 um, full
microscope H&E, and Space Ranger3.0 image/CytAssist alignment. Live scale JSONs
give `bin_size_um=8.0` and microns/pixel P1=0.27380817798463214,
P2=0.2738262923862567, P5=0.27369340955762717. Alignment files are7760/5595/6571
compressed bytes. The cached P1 alignment contains a 3x3 transform; its source
coordinates/direction and actual overlay still require ingestion verification.
Adjacent Xenium is not same-cell truth and is not needed for this pilot.

The original paper explicitly offers public dataset downloads and GEO access.
Its cached article license is CC BY-NC-ND4.0; a separate GEO asset redistribution
license was not found. The current 10x page yielded no readable browser body and
ordinary HTTP GET429; the publisher redirect failed. These are recorded access
limits, not evidence of approval to redistribute files. Public source-offered
research acquisition is the intended scope; no data/model redistribution follows.

The canonical acquisition/preflight scope is
`protocols/PROJECTIVE_DATA_PREFLIGHT_20261016.md`; that owner-maintained protocol,
and the user's actual response, control execution. This note is its derivation
and source evidence, not a second plan. Approval was pending at this checkpoint.

**Location/duplicates:** the canonical local input directory is
`C:/Users/fsy/Desktop/VirtualST_Methods/data/public_crc_hd_20261016/`, with
original source filenames and a receipt, already covered by `/data/` Git ignore.
Repository `data/` and `work/` filename search found the sample metadata, not
these large input payloads. Cross-machine duplicates were not checked. The small
P1 alignment is already cached and may be reused after identity reconciliation.
Do not use the much larger GEO RAW tar or raw FASTQ. Annotation/array contents
will be read only in the approved data step.

**First local workload:** at most one fixed 512-um square, lattice-aligned ROI
per donor, selected by the canonical H&E-only rule. Each full ROI contains at
most4096 8-um atoms; three ROIs contain at most12288. This bounds feature and head
work, not inference units. Reuse the existing approved Kaiko weights if suitable;
new physical crop context/mpp requires a newly recorded feature producer identity
unless preprocessing is demonstrably byte-identical. The older HER2ST context is
not assumed appropriate. Candidate and controls must share the same new frozen
producer within this pilot; no new weights are implied. Dense gene output at128
genes is1572864 values (about12.6 MB in float64) before model/features; this is arithmetic,
not measured feasibility or a final panel choice. Gene selection must be fitted
inside training donors and frozen before P5 labels are opened.

**Input contract before fitting:** inspect count feature/barcode headers, sparse
storage and exact coordinate join; check H&E orientation/transform on a small
overlay; establish image-only tissue/ROI selection; reconcile any retained-count
catalogue with the complete physical lattice. Missing filtered barcodes are not
zero counts. A pooled node is observed only when its full declared atom union is
measured, otherwise use an explicitly smaller supported union or mark it missing.
Record this support choice before constructing frontiers. Count-derived cell
types, deconvolution and selected easy-expression regions are not input features.

**Runtime:** root reports local RTX4060Laptop8188MiB, RAM16858472448 bytes and
32logical CPUs. This delegate imported h5py3.16.0, pyarrow24.0.0,
tifffile2026.6.1, imagecodecs2025.11.11, zarr3.2.1, torch2.6.0+cu124 and numpy2.4.6
successfully on Python3.12.5. OpenSlide is absent; a tifffile/Zarr tiled route is
available to try, but actual BTF tiling/codec and chunked access are unverified.
No installation is currently required. Free repository-drive space was
260755783680 bytes. Historical encoder timing is not extrapolated to fine ROIs.

Gzip compression means ROI cropping does not avoid the full image download.
Stream decompression to a separate derived BTF; inspect its structure before any
whole-image allocation. Uncompressed sizes are unknown. The canonical total
incremental disk ceiling is **100GB including compressed inputs, derived BTFs,
features and scratch**, not100GB plus downloads. Abort before the cap; it is a
ceiling, not an uncompressed-size estimate. The initial local resource targets
are8GiB process RSS and6GiB GPU allocation, subject to the canonical protocol.
Retain original downloads and receipts on a stop. Start with the first4096-atom
ROI and bounded local IO/encoder/head checks; do not extend the one-ROI-per-donor
scope implicitly. Sparse H5 column extraction, bounded Parquet reads,
windowed TIFF decoding and sequential case gradient accumulation avoid requiring
the complete gene-by-slide matrix or all image pixels in RAM.

The present dependency is explicit permission for the new large public-data
acquisition after the source prototype is reviewable. Local bounded work is the
first route; there is no demonstrated rental-server need. If actual BTF layout,
encoder memory or measured local throughput defeats this bounded route, prepare
that concrete missing capability before requesting a server or installation.
No fine accuracy, clinical utility, physical savings or independent confirmation
has been established by the source construction or resource checks.
