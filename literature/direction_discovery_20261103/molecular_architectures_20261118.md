# Molecular architectures from H&E to native spatial RNA

Date: 2026-11-18. Status: OPEN_CONSTRUCTION. This document owns proposals, explicit invented arithmetic, closest-source distinctions and a preferred next construction. No real experiment, data download, model fit or scientific validation was performed here. The linked implementer receipt separately records executed deterministic invented checks with zero training steps. The live PLAN remains authoritative. Existing engineering edits are untouched.

## Integrated H-only predictor, November 18

The current recommendation joins the history and localization hypotheses through an explicit resident-to-mobile release step. A0 and B below preserve the original alternative formulations and paired arithmetic. The executable joint version returns expected native spot counts. A sampling distribution is a design extension. The output unit is effective detectable RNA on a registered finite panel.

```mermaid
flowchart LR
    H["H&E and pixel size"] --> F["Physical morphology, source density, polarity and permeability"]
    F --> S["Trace two candidate tissue histories"]
    S --> R["Integrate program production, release and degradation"]
    R --> L["Resident RNA stays at origin"]
    R --> M["Mobile RNA requests destinations"]
    F --> M
    M --> A["Shared capacity accepts part of each request"]
    A --> O["Return rejected mass to its source"]
    L --> X["Program field per hypothesis"]
    A --> X
    O --> X
    X --> P["Integrate over capture footprints"]
    P --> G["Mix genes and H-only hypothesis weights to predict spot counts"]
```

A and B also work independently. In **localization** mode the same H-derived local birth and turnover coefficients are integrated at a fixed position, then mobile mass is spatially routed. In **history** mode, trace the two image-supported paths and integrate their different coefficients; all surviving RNA is counted at its own source. The local mode removes both operations. The four modes have the same parameterization and count readout. Use separately fitted matched-capacity controls for a future scientific comparison.

| Source field and original operation | Change in this predictor | Consequence at fixed H and query geometry |
|---|---|---|
| Label-free microscopy learns spatial structure from transmitted light. [Ounkomol et al., Nature Methods](https://www.nature.com/articles/s41592-018-0111-2) | H gives dense latent morphology, local source density and directional confidence on a physical grid. Optional enclosed low-optical-density cavities supply a signed distance cue. | A region with few visible nuclei can still contribute effective RNA. Enclosed bright space alone does not establish a gland identity. |
| Computer graphics uses backward characteristic tracing and interpolation for advection. [Stam, Fig. 6 and advection code](https://graphics.cs.cmu.edu/nsp/course/15-464/Spring07/papers/StamFluidforGames.pdf) | Trace upstream over H-supported paths, sample rate coefficients, then integrate forward in their ordered sequence under each sign. | Two locally identical termini can have different surviving RNA. Distance along a static section supplies a hypothetical order, not elapsed biological time. |
| Tracer kinetic imaging distinguishes residence and inter-compartment transfer. [Patlak et al.](https://pubmed.ncbi.nlm.nih.gov/6822610/) | For each program, solve a finite production/release/decay recurrence. Release feeds a mobile pool with its own degradation, and only that pool can request transport. | A gene program can accumulate locally despite a permissive destination. Relative rates and source strength are latent. The Patlak graphical estimator is not used. |
| CT represents a detector by a sparse projection with pixel-intersection weights. [ASTRA projector](https://astra-toolbox.com/docs/proj2d.html) | Use fractional spot/pixel area, project program amounts, then apply a globally normalized gene composition. | The same field predicts multiple physical footprints, including partial pixels, with additive means for disjoint regions. |
| In the adjacent ST field, Loki Predict weights reference transcriptomes using learned image similarities. [Chen et al., Methods, Eq. 16](https://pmc.ncbi.nlm.nih.gov/articles/PMC12240810/) | Each hypothesis generates a molecular field conditioned on query H, then a physical readout. | Capacity competition can change the distribution between two spots at fixed source mass. Matched nonlinear spatial decoders remain the critical comparison. |

For effective birth rate b, release k and positive degradation rates dR and dM on a path segment of duration h, the implementation advances the pools by

    R1 = (R0 + h*b)/(1 + h*(k+dR))
    M1 = (M0 + h*k*R1)/(1 + h*dM)

At a destination with capacity C and total demand D, each origin/program request u deposits u*C/(C+D). Undeposited amounts are credited back to their own origins. For sign s, program amounts X_s[pixel,program], a capture matrix A[spot,pixel], a row-normalized program composition W[program,gene] and fixed efficiency eta, the predicted count matrix is eta * sum_s prob(s|H) * (A @ X_s) @ W. Sign weights are shared within the supplied image or ROI. This can couple unrelated glands and motivates territory-level orientations with joint destination competition.

**Why the order matters.** A target has capacity 1. Its two equiprobable H-supported histories request 0 or 2 units. Completing each hypothetical tissue first gives (0 + 2/3)/2 = 1/3 in the target spot and 2/3 returned to the source on average. A predictor that pools the two requests before applying exactly the same saturation receives demand 1 and predicts 1/2 in each spot. This is a difference in expected spot counts at fixed inputs and total expected supply. No representation-capacity or empirical superiority claim follows from this constructed example.

```python
from tools.research_hub_20261016.virtual_he_capture import PhysicalGrid, CaptureProjector
from tools.research_hub_20261016.virtual_he_transcriptome import VirtualTranscriptomeConfig, VirtualHETranscriptome

# rgb is floating H x W x 3 in [0,1]; registered boxes are xmin,ymin,xmax,ymax in micrometers.
grid = PhysicalGrid(*rgb.shape[:2], pixel_size_um)
footprints = CaptureProjector.from_boxes_um(grid, boxes_um)
model = VirtualHETranscriptome(VirtualTranscriptomeConfig(genes=256))
counts = model.predict(rgb, footprints, pixel_size_um, tissue_policy="od")["counts"]
```

The example initializes a predictor. Use load_predictor for fitted weights. On a fixed constructed two-spot RGB input (seed 37, 9 x 11, four genes), the parameter-identical local, history, localization and joint forwards returned 3.24585206, 3.24585677, 3.24594662 and 3.24594945 for the first spot/gene. Joint program mass discrepancy was 1.78e-15 and backward gradients were finite. No optimizer step was taken. The prospective discrimination design, named public source and single-donor scope are in A3 and the [experiment design](localization_discriminator_20261118.md).

## Information and prediction contract

At fitting, use registered H&E H, native nonnegative counts Y, observed-entry mask M, native capture geometry and the existing patient/source grouping. At query, use H&E and the same nonmolecular geometry/assay metadata available to every comparator. No query RNA, measured query library total, query RNA clustering, fitted query patient offset or RNA-based query orientation is permitted. An image-derived total-RNA predictor is a fitted model, not a measured exposure. Native zeros remain observations. Unobserved entries do not become zeros.

The proposals target native expected counts, with count distributions specified where needed. The integrated implementation returns the conditional mean. A geometric integration matrix C maps latent physical locations to native capture regions; it is distinct from an image-token pooling matrix. Gene-specific detection is folded into fitted effective rates unless independently calibrated. Unknown capture efficiency and biological abundance cannot be separately identified from counts alone. These architectures therefore initially predict effective detectable RNA, without claiming absolute molecules per cell.

The six ideas below were constructed before closest-source searching. A and B were the first favorites. They change different mathematical operations: conserved routing, history convolution, nonlinear extracellular field solving, budget allocation, discrete genomic segmentation, and section-intersection integration. They are alternatives, not a mandatory six-module stack.

## A. Polarity-directed intracellular RNA routing

### A0. Chosen finite capacity-limited operation: synchronized with executable source

The current executable object is [molecular_localization_20261118.py](../../tools/research_hub_20261016/molecular_localization_20261118.py), with [implementation receipt](../../work/research_hub_20261016/molecular_localization_20261118_receipt.md). It implements source/program budgets, directional endpoint allocation and competitive compartment capacity. The longer-path transport variant A1 below is a separate unimplemented extension, not a description of the present code.

For source c, program p and image-grid location x, H-derived candidate geometry supplies a normalized birth distribution S_cx and a territory-restricted normalized destination kernel K_cpx. Shared RGB heads produce B_cp=softplus(b(H_c)), f_cp=sigmoid(f(H_c)), and capacity C_x=softplus(c(H_x)). The normalized vector from source to its H intensity centroid supplies an axis a_c; a zero centroid displacement supplies the zero vector. The repaired endpoint is source_c + displacement*tanh(direction_p(H_c)+program_offset_p)*a_c. Direction heads and program offsets are scalars along the H axis, with no slide-x/y bias. Then exactly:

    U_cpx = B_cp f_cp K_cpx
    A_cpx = U_cpx C_x / (C_x + sum_p U_cpx)
    R_cp = B_cp - sum_x A_cpx
    X_cpx = A_cpx + R_cp S_cx
    W_pg = softmax_g(gene_logits_pg)
    lambda_xg = sum_cp X_cpx W_pg
    mu_jg = epsilon sum_x capture_mask_jx lambda_xg.

Every source/program conserves B_cp; W's rows sum to one. Capacity is shared across programs within each territory. Candidate territories are disjoint nearest-site regions clipped to a radius and tissue, so this implementation does not pool competition across multiple cells. Rejected localization returns to the birth distribution, rather than disappearing. epsilon is fixed calibration, default one; the model must not infer it from query counts. These are finite phenomenological allocation equations, not a biochemical equilibrium, a motor simulation, Sinkhorn transport or a physical rate estimate.

Current candidate detection selects separated dark H pixels; it is not validated nuclear segmentation. Geometry is fixed and nondifferentiable. Source RGB features, bounded signed scalar displacements, Gaussian endpoints and a small maximum source count make this a minimal executable construction. A symmetric territory has no directed shift, even with nonzero scalar program offsets. H intensity-centroid displacement is not an established apicobasal axis. The executable has no explicit direction posterior or source-ownership mixture; those remain A1 extensions. All lengths are pixels in a persisted input grid. A production implementation must fix a physical pixel size and replace or validate the geometry before interpreting a learned displacement biologically. Axis covariance repairs the former global-direction flaw; discrete source-selection ties and interpolation remain separate rotation-consistency considerations.

Actual fitting seam, checked against the revised source: `fit_counts` defaults to grouped masked native-count MSE and updates shared heads by Adam; it rejects overlapping masks and the caller supplies `group_id` and Boolean `observed_mask` plus the donor split. Squared errors pool over observed entries within each donor/source, then groups receive equal weight. Optional Poisson has the same grouping/masking. NB dispersion, direction-mixture inference and model selection remain unimplemented. `save_predictor` stores state/config and metadata (ordered genes, physical pixel size, stain convention, fitting group IDs); `load_predictor` restores a predictor without training targets. Inference uses the whole fixed H context, computes the field once, and integrates requested masks. Query mask subsets leave the field fixed. Work/memory are dominated by the source-by-program-by-pixel tensor. The linked executable and its linked receipt above own the current source identity and executed check values; this concept record does not duplicate a changing hash.

**Exact two-site invented arithmetic, matching these equations.** Two programs each map entirely to their own gene for the limiting arithmetic illustration. Budgets are B=(8,4), localization fractions f=(3/4,1/2), birth is (1,0), both destination kernels are K=(0,1), and target capacity is 4. Requested target occupancy is (6,2). Accepted occupancy is (6,2)*4/(4+6+2)=(2,2/3). Returned mass is (6,10/3).

| Physical site | Source-only gene 1 | Capacity-localized gene 1 | Source-only gene 2 | Capacity-localized gene 2 |
|---|---:|---:|---:|---:|
| Birth | 8 | 6 | 4 | 10/3 |
| Destination | 0 | 2 | 0 | 2/3 |
| Total | 8 | 8 | 4 | 4 |

At fixed H geometry, removing localization sets A=0 and returns all B to birth. The two-site example is now also executed by the implementer's `allocate_capacity` helper, shared with `forward`. Capacity is a saturating scale; acceptance 8/3 is below 4, not a demand to fill a target marginal. Doubling both B gives requested (12,4), accepted (2.4,.8), and target total 3.2, compared with 8/3 before: a 1.2-fold target increase despite doubled production. This concrete nonlinearity is the increment over a fixed linear redistribution. A generic nonlinear attention/gating model can reproduce it, so that stronger model is essential.

```mermaid
flowchart LR
 H[H candidate source and territory] --> B[Budgets 8 and 4; fractions 3/4 and 1/2]
 H --> K[Directed endpoint kernels]
 B --> U[Requested target 6 and 2]
 K --> U
 H --> C[Target capacity 4]
 U --> A[Accepted target 2 and 2/3]
 C --> A
 A --> R[Return residual 6 and 10/3 to birth]
 A --> F[Sum source and destination fields]
 R --> F
 F --> Y[Gene composition then native capture integral]
```

The executable demo uses finite softmax gene mixtures rather than exact one-hot programs. Its current H pattern and numerical output are owned by the linked implementation receipt, including symmetry, rotation, conservation, capacity nonlinearity, grouped masked MSE and saved-only reload checks. The stable two-site arithmetic above explains the allocation independent of changing image geometry. These are deterministic invented construction/interface checks, not accuracy or a fresh-process deployment. Opposite gene polarities exclude common gene-independent linear blur in that constructed example; they do not exclude program-conditioned nonlinear attention.

Chosen strongest comparator: the same H encoder, candidate geometry, program count, budget head, count loss, split and tuning budget, with unconstrained program-specific destination kernels and a learned nonlinear occupancy gate. Compare conservation/capacity constraints as inductive restrictions, rather than attributing any difference to an inferior local-only baseline. Also retain the source-only ablation, the capacity-unlimited ablation, and an H-only contextual expression model. The prospective orientation/MSE experiment below supersedes the earlier loose deviance proposal as A's next discriminating design.

### A1. Optional longer-path extension, not implemented

### Molecular object and useful effect

A nucleus-bearing source can produce transcripts whose detected destination lies in an apical/basal cytoplasmic compartment or an extended cellular process. H contributes source morphology, lumen/basement-membrane geometry and feasible paths. Gene identity changes retention and transport. The useful effect is to predict RNA-rich, nucleus-poor capture regions without inventing local transcription there, while maintaining a source budget. Prefer well-oriented epithelial glands as the first construction domain: routine H&E generally cannot resolve individual axonal/dendritic paths through neuropil.

Let b_ig = softplus(f_g(H around source i)) be effective source abundance, including cell size/state effects. For each source, construct a small set of H-supported path hypotheses d, including both polarity directions and an unresolved/local hypothesis. Path ownership is probabilistic and source-specific; intersecting paths do not merge cells. A nonnegative transition matrix P_id follows that source's feasible geometry, including a self-loop. Each column sums to at most one, with the deficit going to an explicit outside-section/loss state. For each gene, use a retention parameter r_g in (0,1]. With L transport steps,

    T_idg = r_g * sum_{l=0}^{L-1} (1-r_g)^l P_id^l
            + (1-r_g)^L P_id^L.
    x_qg = sum_i b_ig sum_d pi_id(H) [T_idg]_(q,i).
    mu_jg = sum_q C_jq x_qg + background_jg(H).

The final term retains the remaining in-domain mass after L steps; mass already sent outside is tracked separately. This finite operation avoids an infinite-series truncation that silently loses mass. A short panel of learned retention classes can replace one independent r per gene. Distances must enter P in physical units, so resampling H does not change transport length. Training-only RNA sequence/motif metadata, if later used, must be given equally to the strong comparator; the initial operation requires none.

Direction is anatomical polarity, not synaptic afferent/efferent identity. Axonal RNA transport direction and electrical signal direction are different objects. In brain, H cannot establish which soma owns a passing neurite, and source somata may lie outside the section. Retain outside-source background and posterior path mixtures; do not reverse-engineer a connectome from H. At a symmetric gland, pi retains both directions unless fitting examples teach a transferable H cue. Prediction averages the resulting destination fields.

### Complete fitting and deployment

Initialize local retention, then fit b, retention classes and the H direction/ownership logits jointly with masked NB native-count likelihood. Use differentiable finite sparse matrix multiplications. Constrain source sharing through low-rank gene loadings and retention classes, and constrain background to a low-dimensional H field so it cannot reproduce arbitrary routed counts. Tune L, regularization and the allowed path family on fitting-patient validation only. Marginalize direction hypotheses through a mixture likelihood; a mean-only NB fit is an approximation that should be labeled if used. Save image weights, geometry rules, gene loadings, retention parameters, mixture logits and dispersion. Query computes H geometry, source rates, route mixtures, finite transports, capture integrals and native predictive means. No query optimization is required. With D hypotheses and E feasible edges, routing costs O(D L E G); gene retention classes permit reuse but do not remove the source-rate multiplication.

### Invented worked example: where the same source RNA is counted

One gland source has detectable abundances b_A=80 for a transport-enriched transcript and b_B=40 for a retained transcript. Three disjoint destination atoms are soma S, basal process P and distal process D. The local model puts all molecules at S. The learned routing probabilities are A=(.25,.50,.25), B=(.90,.10,0). Thus:

| Destination | Local A | Routed A | Local B | Routed B |
|---|---:|---:|---:|---:|
| S | 80 | 20 | 40 | 36 |
| P | 0 | 40 | 0 | 4 |
| D | 0 | 20 | 0 | 0 |
| Sum | 80 | 80 | 40 | 40 |

These are invented expected counts, not observed results. A generic context predictor could learn the same means; the proposal's distinctive constraint is source-budget conservation plus gene-selective destination assignment.

```mermaid
flowchart LR
 H[H&E source and polarity geometry] --> B[Source rates A 80 and B 40]
 H --> P[Path hypotheses and direction probabilities]
 B --> T[Gene-specific retention and finite transport]
 P --> T
 T --> X[S 20/36; P 40/4; D 20/0]
 X --> C[Native capture integration]
 C --> Y[Native expected counts]
```

If capture footprints overlap, for example R1=S+half(P) and R2=half(P)+D, the means are A=(40,40), B=(38,2). If these describe physical competing capture, C must allocate each molecule at most once and the half-weights satisfy that rule. If they instead describe computational windows counting the same molecules repeatedly, those windows are correlated summaries, not independent training replicates. Fit disjoint atoms/native captures or use their joint aggregation law. A full overlap R1=S+P, R2=P+D gives A=(60,60) because P is counted twice; summing those windows is not a molecular conservation check. Uncertain boundaries are integrated over C hypotheses, separately from biological transport hypotheses.

### Closest sources, counterexample and repair

[Raeann Goering, Ankita Arora, Megan C Pockalny and J Matthew Taliaferro, eLife 2023;12:e80040](https://elifesciences.org/articles/80040) used Halo-seq, reporter RNA and smFISH, with RBP/motor perturbations, to investigate localization across epithelial and neuronal geometries. Their shared localization findings support gene-selective transport but directly undermine a rule equating appearance with localization. Our changed operation predicts detectable destination counts from H with latent gene-specific routing; their experiments measured localization and its molecular control. This source supports a biological dependency, not evidence that H identifies routing. The full author list was checked against the [publisher article PDF record](https://cdn.elifesciences.org/articles/80040/elife-80040-v1.pdf).

[iStar](https://pmc.ncbi.nlm.nih.gov/articles/PMC11260191/) learns superpixel expression from hierarchical H features with aggregate spot supervision. That already covers H-informed fine-resolution RNA allocation. The distinction here must survive replacing its local decoder with a source-conditioned decoder: separate source abundance, source-owned directed transport and capture, with conserved routing. Merely predicting dense RNA before aggregation is not a distinction.

Counterexample: two tissues have identical H but different LARP1 activity and hence opposite localization. Any H-only predictor must average their possible outcomes. Repair: represent transferable conditional routing classes and uncertainty, avoid claims of recovering actual motors, and choose a setting where repeated glands provide observable polarity and replicated gene-dependent destination patterns. A second counterexample is T b equivalence: changing b and T can leave every capture mean unchanged. Constrain routes and share b across paired gland geometries; still claim only the identifiable destination prediction unless independent localization resolves source attribution.

Strong same-H competitor: a contextual cell/superpixel transformer with the same multiscale image features, geometry, gene embeddings, output distribution, training splits and tuning budget, allowed gene-specific directional attention and native aggregation. A weaker isotropic smoothing baseline is insufficient. One prospective discriminator: held-out patients with gland polarity and varying source-to-capture displacement, comparing native deviance for retained versus transported gene groups against that transformer and a routing-disabled architecture. Prespecify the gene groups using fitting-only evidence. The predicted distinctive interaction is improvement concentrated where a visible source lies outside the destination capture but its H-supported basal region enters it. Randomizing polarity while preserving distances should remove that interaction. This is one matched factorial experiment, not a claim of completed benefit or biological causality.

### A2. Closest H-to-cell/subcellular prior, strengthened search

| Primary source and read depth | Existing operation relevant here | Consequential distinction still required |
|---|---|---|
| [HistoCell: Systematic inference of super-resolution cell spatial profiles from histology images](https://www.nature.com/articles/s41467-025-57072-6), Nature Communications 2025; original indexed Methods and [author repository](https://github.com/recolyce/HistoCell) | Nucleus morphology/topology and hierarchical cell features predict cell-type/state proportions under deconvolution-derived weak supervision; nucleus predictions aggregate to proportions for loss. | H-only nuclear cell-state maps and weak aggregation are established. A predicts a conserved gene-count field with within-territory displacement and capacity competition; HistoCell's main output is cell types/states, not individual transcript positions. |
| [GHIST](https://doi.org/10.1038/s41592-025-02795-z), Nature Methods 2025; indexed original Methods including equations 9-12 | Nucleus embeddings predict expression, optionally mixing reference profiles, with cell-type supervision and neighborhood cross-attention. Trained using paired H and subcellular assays, with output expression per cell. | Cell-context molecular inference is established. The remaining distinction is within-source destination allocation and nonlinear competition, evaluated against an equally contextual decoder. Match external reference access if GHIST reference profiles are enabled. |
| [sCellST](https://pmc.ncbi.nlm.nih.gov/articles/PMC12858858/), Nature Communications 2026 (DOI contains 2025); original indexed pipeline/Methods | H nucleus crops become embeddings; cell gene predictions aggregate into measured spot expression for MIL supervision; deployment uses H alone. | Source-level prediction followed by native aggregation is directly anticipated. A must earn value from intracellular displacement/capacity, not call aggregation a new paradigm. |
| [Pixel2Gene](https://pmc.ncbi.nlm.nih.gov/articles/PMC13160145/), original indexed Methods | Registers transcript coordinates to H and bins at approximately 8 micrometers; learns multiscale image-to-expression maps with high-quality fitting regions; supports unmeasured regions and new H-only sections. | Fine-grid output and transfer to H-only samples are established. Compare its image decoder with equal raw-count targets and fitting-only quality rules; our native-zero inclusion differs from filtering low-count fitting bins. |
| [CELLO](https://arxiv.org/abs/2609.36429), September 2026 preprint; abstract only | Single foundation-model pass, per-cell grid sampling and distance-decay cross-attention for paired H/Xenium prediction. | Scalable cell-context encoding is a strong candidate frontend/control, not an A contribution. Full Methods not audited here. |
| [VOICE](https://arxiv.org/abs/2608.08366), August 2026 preprint; abstract only | Paired H/Xenium multimodal alignment and single-cell expression prediction. | Molecular supervision and pretrained cross-modal alignment may supply a stronger empirical comparator than local H regression. Full Methods not audited here. |
| [Predicting Single-Cell Spatial Gene Expression from H&E using Pathology Foundation Models](https://arxiv.org/abs/2611.13649), November 2026 preprint; abstract only | Adaptation of pathology foundation models to paired H/Xenium 5K single-cell prediction. | The generic reference must be properly adapted, rather than a zero-shot encoder with an underfit head. |
| [ELLA](https://www.nature.com/articles/s41467-025-64867-0), original abstract | Models within-cell spatial RNA variation from high-resolution spatial transcriptomic measurements. | Subcellular RNA localization modeling itself exists. ELLA is an adjacent measurement-analysis comparator, not established H-only destination prediction. |

Search terms explicitly included HistoCell, H&E/Xenium, single-molecule position prediction, subcellular localization and cell/spot aggregation. The inspected sources often predict a gene vector per cell or superpixel, whereas the proposed A0 outputs a continuous-grid expected count field. A count field is not a prediction of the unique coordinates of each random molecule. No searched primary source has yet been verified as exactly the same territory-conserved, capacity-coupled H-only operation; this bounded search does not establish absence. A program-conditioned nonlinear attention layer can express A0's map, so the prospective contribution is its constrained molecular inductive structure and useful native prediction, not a claim of greater universal expressiveness.

### A3. Concrete dataset and non-circular prospective orientation experiment

**Verified dataset, not downloaded:** [10x Genomics FFPE Human Breast Cancer with 5K Human Pan Tissue and Pathways Panel plus 100 Custom Genes](https://www.10xgenomics.com/datasets/xenium-prime-ffpe-human-breast-cancer). The provider records Xenium Onboard Analysis 3.0.0, post-Xenium H&E processing, transcript-coordinate output in `transcripts.zarr.zip`, a post-Xenium H&E/alignment workflow, and one donor. The [provider's transcript format](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-understanding-outputs) specifies gene identity and x/y/z molecular coordinates; the exact v3 bundle schema must be checked at acquisition. This establishes availability of H and gene-resolved coordinates in the same-section workflow. Registration accuracy, file hashes, effective panel and H visibility have not been locally inspected.

Use this named sample for prospective geometry/interface feasibility, not a donor-generalization claim. A patient-grouped study additionally requires a verified donor manifest for multiple compatible same-panel specimens; none is claimed assembled. Public serial sections or technical replicates from one tissue block are one donor. The [provider's separate 12-sample breast biomarker collection](https://www.10xgenomics.com/datasets/xenium-ffpe-human-breast-biomarkers) is a possible cohort lead, not a verified 12-donor compatible replacement. Panel and donor identities must be resolved before freezing any cross-patient study. No download or fit is authorized by this paragraph.

**One factorial experiment, prospectively defined:**

1. Before displaying any RNA layer, annotate epithelial gland lumen, nuclear side and outer tissue boundary from H alone. A blinded pathologist or a fixed H-only segmenter sets apical-to-basal axes and H visibility/exclusion flags. Freeze those annotations and a registration-error tolerance before revealing outcomes. Isolated tissue regions with no identifiable gland axis remain an explicitly ambiguous stratum; do not choose axes by maximizing gene asymmetry. Existing prototype intensity-centroid vectors must first be compared with these independent H axes; they are not accepted as polarity ground truth.
2. Register H using structural images/landmarks and provider transforms, not target-gene localization. Keep transcript `cell_id`, RNA-derived boundaries, RNA cell types and transcript positions out of prediction inputs. Coordinates are outcomes only. Freeze disjoint physical square bins (for example 8 micrometers, subject to a prespecified registration tolerance), gene panel and gene-quality cutoff; count decoded noncontrol molecules in those bins. These are fixed raw molecular-count aggregates derived from native coordinates, not platform-native Visium bins. Retain bins with zero counts and nuclei-poor territory. Preserve original coordinates and count rule for traceability.
3. Partition by donor before fitting. Select localization-prone versus retained gene groups using external molecular evidence or fitting donors only; never use held-out asymmetry to choose the groups. All model/capacity/radius/regularization decisions use nested fitting-donor validation. Apply the same H regions, genes, grid and count targets to A0, generic program-specific nonlinear kernel/gate, source-only and no-capacity variants. Extra image encoders, RNA priors or reference profiles must be matched. The revised `fit_counts` supports the required group-balanced masked native-count MSE; provenance of group IDs remains the caller's responsibility.
4. Freeze predictions. Analyze raw-count error and a secondary signed axial molecule displacement within H-defined glands, including its difference from tangential displacement. Use independently annotated H axes for both observed and predicted summaries. Apply a prespecified 90-degree axis perturbation to the directional input of both A0 and the generic directional comparator with all other inputs fixed; this is an algorithmic intervention, not a biological intervention. A0 currently has no independent annotated-axis input, so that interface must exist before this branch is executed. Rotation of H and coordinate frame together tests equivariance separately; the repaired scalar offsets follow the H-derived axis rather than slide coordinates. Actual rotation-check scope belongs to the implementation receipt.
5. The localization-specific consequence is better held-out native-count prediction in the independently H-defined axial distal bins, together with correct gene-selective signed asymmetry. It should weaken when the axis is perturbed, after controlling nucleus distance, gland shape and source density. Source-only errors should differ from no-capacity errors under high predicted occupancy. An effect only on total gland abundance supports expression prediction, not localization. Equal performance of the unconstrained nonlinear comparator rejects the claimed benefit of the molecular restriction.

**Primary endpoint:** for donor d, let S_d be its sections and O_ds its frozen observed bin-gene entries. Compute

    MSE_d = sum_{s in S_d} sum_{(j,g) in O_ds}(Y_dsjg-mu_dsjg)^2 / sum_{s in S_d}|O_ds|
    macro_MSE = mean_d MSE_d
    relative_gain = 1 - macro_MSE_A0 / macro_MSE_strong_comparator.

This pools entries within donors and then equally weights donors, matching the implemented objective. Large sections contribute more entries within a donor, while no donor gains extra independent weight through section count. Keep raw native molecule-count units, panel and bins identical. Report paired donor error differences, donor-level uncertainty and every prespecified stratum, with count deviance and per-gene results secondary. Do not count cells/bins as independent replication. If evaluating the project's >=20% goal, the frozen success threshold is relative_gain>=0.20 against the selected strong same-information comparator, with uncertainty and sample limitations reported; algebraic demo performance does not count. The one verified donor above cannot provide this patient-grouped evidence. This design is prospective and not an executed or released experiment.

## B. H-anchored transcription history filtered by RNA survival

### Molecular object and useful effect

Cells can retain transcripts after a generating program ends. A local morphology-to-expression map may miss a trailing molecular pattern if morphological transitions and RNA turnover occur on different scales. Let H define a distribution over ordered paths through one plausible differentiation compartment, rather than asserting that every spatial axis is time. Use one shared, nonnegative low-dimensional transcription drive u_k(t), gene loading w_gk>=0 and relative decay gamma_g>0:

    a_g(t) = sum_k w_gk u_k(t)
    x_g(t+Delta) = exp(-gamma_g Delta) x_g(t)
                  + [1-exp(-gamma_g Delta)] a_g(t)/gamma_g.
    mu_jg = sum_i C_ji x_g(t_i(H)).

The recurrence is exact for piecewise-constant drive. At each branch, daughter paths inherit the parent molecular state and develop branch-specific drive; branches are not averaged before the recurrence. State is per cell, not molecular flow between successive spatial cells. The tissue ensemble is assumed to sample comparable trajectories. This assumption is plausible only in selected renewal/development structures, not arbitrary tumor coordinates.

### Complete fitting and deployment

Construct H-only candidate path orderings and their reverse. An image network predicts branch probabilities, positive interstage increments, and K low-rank drive coefficients on a fixed knot grid. Normalize each complete path duration to one to remove time-scale freedom; learn decay in those relative units, with bounded class-specific values rather than arbitrary per-cell rates. Source-only count likelihood jointly fits initial states, gene loadings, drive and H trajectory maps; use a fixed small K and penalty on drive changes. Normalize each drive's integral and let its gene loadings carry amplitude, removing drive/loading scale redundancy. The count likelihood marginalizes the finite path/branch hypotheses. Do not infer paths with evaluation RNA. Save recurrence parameters and H maps; at deployment H alone sets order/drive and evaluates the recurrence and capture. Work is O(N K G + J G) on J path stages, times the finite number of path hypotheses.

### Invented worked example: same current drive, different residual RNA

Two genes finish a short induction phase with x_short(0)=x_long(0)=100. Production then switches off. Relative half-lives are one and four path-time units. Consider an equally weighted population of two post-shutoff stages t=1 and t=2 whose current local drive is indistinguishably zero. The optimal squared-error predictor given only that ambiguous current drive is the conditional mean across these stages: 37.5 for the short-lived gene and approximately 77.40 for the long-lived gene. H context resolves the two stages in the proposed illustrative setting; the survival recurrence then returns:

| Time since shutoff | Local short | History short | Local long | History long |
|---|---:|---:|---:|---:|
| 0 | 100 | 100 | 100 | 100 |
| 1 | 37.5 | 50 | 77.40 | 84.09 |
| 2 | 37.5 | 25 | 77.40 | 70.71 |

For separate native captures at times 1 and 2, the former conditional-mean model repeats (37.5,77.40), whereas the history model yields (50,84.09) and (25,70.71). Its short-gene conditional-mean squared bias is 156.25 per capture; the exact recurrence removes that bias in this invented noiseless setting. If both cells are pooled into one capture, both predictors give the same aggregate (75,154.80): spatial resolution is necessary to distinguish this example. This does not imply a count-noise floor of zero or a gain on real data. A strong same-H contextual predictor can also infer stage and match the recurrence; the experiment tests the benefit of a shared survival constraint over that strong comparator, not access to additional image context.

```mermaid
flowchart LR
 H[H&E compartment and maturation geometry] --> O[Path and reverse-path mixture]
 H --> U[Shared transcription drive on path]
 O --> R[Gene-specific survival recurrence]
 U --> R
 I[Initial RNA and relative decay classes] --> R
 R --> X[Residual short and long RNA fields]
 X --> C[Cell-to-native capture integral]
 C --> Y[Native expected counts]
```

### Closest sources, counterexample and repair

[RNA velocity](https://pubmed.ncbi.nlm.nih.gov/30089906/) and [scVelo](https://doi.org/10.1038/s41587-020-0591-3) establish transcription/splicing/degradation dynamics as existing machinery. The [authors' dynamical-model documentation](https://scvelo.readthedocs.io/en/stable/DynamicalModeling.html) explicitly describes alternating rate and latent-time estimation from unspliced/spliced trajectories. Our observable is total native counts during fitting and H alone during deployment. The changed operation is an H-amortized shared-history convolution, with neither spliced/unspliced query information nor a velocity claim. Removing that molecular information makes inference harder, not intrinsically novel.

For any differentiable positive trajectory x_g(t), choosing a_g(t)=x'_g(t)+gamma_g x_g(t) explains it for many gamma_g. Rescaling time and all rates also leaves counts unchanged. Therefore unconstrained gene-specific history and lifetime estimation is nonidentifiable. The repair above fixes a relative clock and forces many genes to share a few drives, retaining competing path orientations. Even then the useful estimand is the destination abundance field; actual transcript age requires independent kinetic evidence. Histological maturation may instead mark stable cell types, making any history story unnecessary.

Strong comparator: same-H contextual transformer with a learned arbitrary gene-specific convolution on the same H path grid, matched capacity and fitting budget. One prospective discriminator: patient-held-out native prediction along morphologically matched renewal compartments, stratified by distance downstream of a prespecified H transition and by fitting-only learned decay class, against the arbitrary-kernel comparator and shuffled-decay controls. A shared kinetic constraint must improve held-out prediction, not merely reproduce a pleasing monotone trajectory. Reject B if the unrestricted matched path model matches it or the direction mixture remains fully symmetric and provides no gain.

## C. Extracellular signal fields with receptor consumption

H identifies putative sending cell states, receiving cell states and tissue barriers. Predict source secretion s_l(H), receptor capacity R_l(H), and barrier-dependent diffusion D_l(H). On an H mesh, solve a positive steady-state field by fixed finite damped updates for

    -div(D_l grad c_l) + delta_l c_l + R_l c_l/(K_l+c_l) = s_l.

Then predict a transcriptional drive from receptor occupancy, add cell-intrinsic H drive, and map positive RNA rates through C to native counts. Train end-to-end masked count likelihood through a fixed solver budget, with positive bounded diffusion/uptake and fitting-only validation of truncation error. Save H encoders, constitutive coefficients and RNA response map; query solves the same field using H alone. This transports extracellular ligands and changes recipient transcription; A transports already-made intracellular RNA. Their conservation equations and targets differ.

[COMMOT](https://www.nature.com/articles/s41592-022-01728-4) already models competing ligand/receptor species with spatial constraints and examines downstream expression. Its original operation uses observed molecular distributions. Our candidate uses predicted H source/receiver capacities and explicit H barrier-dependent fields as the native RNA predictor. Counterexample: a diffuse cytokine gradient absent from H breaks the prediction; a flexible response map can also absorb the whole solver. Repair: bounded response tied to occupancy and a learned low-rank cell-intrinsic term, with the field contribution assessed independently. Strong competitor: same-H message-passing transformer with matched range and barriers. Single discriminator: held-out opposite sides of a visible barrier with matched Euclidean source distance; test barrier-by-source-distance native deviance interaction and permeability ablation. Requires permeability to correlate with H-visible structure; if it does not, prefer learned graph attention. Source-specific ligand identity is not proven by endpoint RNA prediction.

## D. Cell RNA capacity with competitive gene allocation

Predict per-cell effective RNA capacity B_i=softplus(f(H_cell,H_context)), allocation p_ig=softmax_g(h_g(H_i)+lambda_g z_i), and native mean mu_jg=sum_i C_ji B_i p_ig. Train total-count and conditional gene-allocation likelihood jointly on the observed panel, accounting for missing genes by the correct partial likelihood. Add an explicit unmeasured-gene category only if calibration supports it; otherwise B is panel capacity. At deployment both B and p come from H. Shared capacity makes a change in one program trade off against others instead of independently inflating every gene. Save capacity/allocation image maps and count-dispersion law; work is O(NG).

[Padovan-Merhar et al.](https://pubmed.ncbi.nlm.nih.gov/25866248/) link cell volume and transcript abundance experimentally; this does not make a two-dimensional H section a calibrated cell volume. The statistical factorization is familiar and adjacent to the repository's existing morphology-count constructions. Counterexample: stain/section thickness rather than RNA capacity predicts nuclear area. Repair: marginalize plausible section offsets, give the same size/stain covariates to a strong independent-gene NB comparator, and define B explicitly as detectable panel abundance. Single discriminator: held-out patient native count deviance across cell-size strata, capacity head versus independent-gene head and a generic shared-depth factor. Decision: retain as a useful comparator/component; reject as the flagship molecular innovation because a generic intensity factor can coincide with its main operation.

## E. Discrete genomic dosage programs with H-dependent domain boundaries

Infer H-only region assignment probabilities, then a short sequence of discrete copy-state categories along ordered chromosome bins. Multiply baseline cell-state RNA by a bounded gene-specific dosage response, aggregate through C and fit native counts. At fitting alternate a forward-backward genomic chain update with image-region and emission updates; at inference H predicts a distribution over dosage-program templates learned only in fitting donors. Integrate over templates rather than assigning a new patient's clone identity from arbitrary labels. Saved state contains templates, image mapper, dosage response and dispersions. Complexity is O(K B S^2 + NGK), for K templates, B genomic bins and S dosage states.

[STARCH](https://pmc.ncbi.nlm.nih.gov/articles/PMC9876615/) combines spatial HMRF clone assignments and genomic HMM copy profiles; [CalicoST](https://www.nature.com/articles/s41592-024-02438-9) adds allele-specific inference. These are close computational parents, not evidence for H-only genotype recovery. Our distinction would be predicting native RNA from H-conditioned genomic dosage uncertainty. Counterexample: two clones have indistinguishable H and different dosage. Repair: predict mixtures, restrict to recurrent dosage programs, do not claim genotype. Strong competitor: same-H chromosome-grouped multioutput decoder with equal parameter count and ordinary smoothness. Single discriminator: donor-held-out native RNA for contiguous chromosomal groups, with genomic order permuted in one control. Decision: secondary; the cross-patient image-to-dosage seam is weak and may teach tissue-type proxies rather than clone biology.

## F. Nuclear/cytoplasmic RNA sampled by a tissue section

Predict cell-center/shape hypotheses from H, a nuclear and cytoplasmic RNA profile for each cell state, and a distribution over out-of-plane section offsets. Integrate the compartment densities over the section slab and each capture region, then marginalize offsets. Train masked count likelihood with a fixed quadrature over offsets, shared compartment profiles and source-patient validation. Save H shape map, quadrature, compartment profiles and detection law. Query performs geometric intersection and sums native means. This is a stereological observation operator; it creates neither directed transport nor historical transcription. Work is O(NQG) for Q offset hypotheses with precomputed intersection fractions.

[Baysor](https://www.nature.com/articles/s41587-021-01044-w) uses molecular positions/composition and optionally image information to infer cell segmentation. It is an adjacent assignment method, not the same H-only section-intersection predictor. Counterexample: multiple 3D cell shapes/offsets yield identical 2D H and different RNA totals. Repair: integrate their conditional distribution and fit effective compartment rates, instead of selecting one inferred 3D truth. Strong competitor: H-conditioned nucleus/cytoplasm area regression with exactly the same features and count likelihood. Single discriminator: held-out native counts stratified by nuclear eccentricity and nucleus-to-cytoplasm area, with matched shape-aware decoder and quadrature-disabled control. Decision: potentially useful assay-aware correction; its value depends on nuclear versus cytoplasmic gene profiles being stable enough to transfer.

## Decision and theoretical dependencies that change actual computation

Choose **A0, finite capacity-limited intracellular RNA allocation in oriented epithelial structures**, for continued construction. Its first missing seam is the H-only extraction of reproducible source/polarity/capture geometry, and the identifiability of gene-selective displacement at native resolution. A1 longer-path routing is an optional unimplemented extension. B remains the second developed alternative. D should strengthen the shared comparator rather than become a separate flagship. C has a distinct mechanism but substantially more hidden biochemical quantities. E and F carry explicit H-unobservability bottlenecks.

1. **Positive mass allocation:** A0's accepted occupancy plus returned source mass conserves its source/program budget; shared capacity introduces nonlinear competition. A1's optional substochastic transition additionally tracks outside-section loss. These are different finite operations. Conservation applies to physical atoms, not overlapping summary windows. An expressive nonlinear attention comparator can represent A0, making generalization under the restriction the actual question.
2. **System identification:** A's factorization C T b and B's production/decay equation admit observational equivalences. Sharing source programs/routes or transcription drives reduces equivalences but does not prove unique molecular parameters. The target remains native count prediction.
3. **Linear system survival kernels:** B's exponential recurrence ties early/late gene behavior through a small parameter set and gives finite exact updates for piecewise-constant drive. Arbitrary kernels are the required strong comparator; equal performance would favor the less interpretively demanding one.
4. **Reaction-diffusion positivity and boundary conditions:** C needs nonnegative stable updates and finite-domain boundary conditions; unconstrained solver iterations can generate negative concentrations or boundary artifacts. A no-flux barrier has a specific downstream count consequence.
5. **Compositional count laws:** D's capacity and gene allocation separate total abundance from composition; missing genes change the observable sum. Conditioning on measured query totals would violate the H-only contract.
6. **Hidden-state sequence structure:** E shares a dosage state across neighboring genomic bins, so genomic permutation destroys a real structural assumption. Spatial smoothing alone is not its distinctive operation.
7. **Stereological integration:** F marginalizes unobserved section offset rather than treating a 2D area as 3D volume. The resulting posterior mean can differ systematically for nucleus-heavy versus cytoplasm-heavy transcripts.

All discriminators above are proposed designs, not approved/released experiments. If later selected, retain the current fixed native panel/ROIs and patient/source units where applicable; any required additional localization or kinetic assay is a separate scientific dependency, not a silently available input. The first real discriminator must establish a count-prediction increment against a strong same-information model before interpreting source attribution, transcription age, signaling, dosage or three-dimensional anatomy as recovered biology.

## Source-reading receipt and remaining uncertainty

Constructed the six operations and selected A/B before browsing. Read original-source indexed text for Goering localization experiments, iStar's superpixel weak supervision, COMMOT's collective transport/downstream operation, and STARCH's HMRF/HMM plus alternating Viterbi/ICM updates. Read the authors' scVelo dynamical tutorial directly, including input layers and rate/latent-time update description. Some publisher and PMC full-page requests returned anti-bot challenges; the eLife PDF exceeded the browser limit. Baysor, Padovan-Merhar, CalicoST and RNA-velocity records were verified at primary abstract/method-summary level. No exhaustive novelty claim or complete full-Methods audit is made. These reading limits leave, especially for A, the question of an existing histology predictor with the same source-owned gene-selective transport operation unresolved. That precise parent operation should be checked before claiming originality.


## V059: independent territory directions with shared destination competition

Implemented in `virtual_he_territories.py` and integrated into
`VirtualHETranscriptome` through `orientation_scope="territory"`.
The fixed integer partition is derived from H or H annotations, never RNA.
Its IDs cover the image and run from zero without gaps. Each origin keeps its
territory sign throughout history integration and transport; a path crossing
another territory samples its H fields without adopting that territory's sign.
This source-attached history convention makes both sign-specific pools reusable.

For destination j let N(j) be the territories with geometrically incident edges.
For each edge e from territory t, q_e(z_t) is the request after its path bottleneck.
With independent H-only Bernoulli probabilities p_t, compute

    E[a_e] = sum_{z_N(j)} prod_t p_t^z_t (1-p_t)^(1-z_t)
             q_e(z_t) C_j / (C_j + sum_f q_f(z_owner(f))).

Directions outside N(j) sum to one. The computation streams local configurations
and aggregates each accepted edge both at its destination and against its exact
source. Expected retention is expected source mobile mass minus expected accepted
outflow; resident mass is added at its origin. Thus conservation holds per program,
nonnegative retention follows from each configuration, and total incoming deposition
is bounded by C_j. Expected counts follow by the unchanged linear physical projector
and gene composition. Loss remains equally patient-weighted masked native MSE.
Saved config and parameters preserve the choice; a new H query supplies its partition.

Original-method transfer: Kschischang, Frey and Loeliger, IEEE TIT 47 (2001),
498-519, doi:10.1109/18.910572. Read web text through the start of Section II-A
and requested page 500-501 screenshots on 2026-11-18; this is partial source reading,
not completion of the paper. Source: https://www.isiweb.ee.ethz.ch/papers/arch/aloe-2001-1.pdf
The distributive-law elimination of irrelevant variables transfers from graphical
inference to each physical acceptance factor. We do not run loopy belief propagation:
the H sign prior factorizes, and each acceptance is marginalized exactly. Correlated
territory priors would require their joint local marginals and are a different model.

A two-territory witness has independent probability 1/2 of each requesting one unit
at a common destination of capacity one. Deposition is (0 + 1/2 + 1/2 + 2/3)/4 = 5/12.
The coupled global-sign control gives 1/3; averaging demand first gives 1/2. These
are distinct predictions for constructed inputs, not measured biological gains.
Full global-configuration enumeration independently matches local outputs and
parameter gradients. Tests also check source conservation, destination capacity,
nonnegative retention, all four operation modes, the single-territory global-control
identity, gene/query projection, orientation gradients, and saved-only reload.
Command: `python -m unittest discover -s tests -p test_virtual_he_territories.py -v`.
Result: 3 tests pass. No real fitting or server computation was executed.

Usage (in addition to the preceding image/capture setup):

```python
cfg = VirtualTranscriptomeConfig(genes=len(gene_ids), orientation_scope="territory")
model = VirtualHETranscriptome(cfg)
result = model.predict(image, capture, pixel_size_um, tissue,
                       territories=h_derived_integer_partition)
```

The implementation stores O(PHW) outgoing geometry and streams 2^|N(j)| local
configurations. It avoids exponential cost in all slide territories, but crowded
neighborhoods remain expensive. Zero interpolation-weight edges remain present so
piecewise geometry derivatives are preserved.

The next scalable construction is a one-dimensional Laplace factorization. For an
edge active under sign s of territory t, let D_u(s) sum every incoming request from
territory u. Then

    E[a_e] = p_t(s) q_e(s) C * integral_0^infinity
      exp(-(C+D_t(s))*v) prod_(u!=t) sum_r p_u(r) exp(-D_u(r)*v) dv.

This is our derived representation of the existing acceptance law, not a novelty
claim. It changes summation over neighboring signs into products per quadrature
node. It is not yet implemented: finite-node accuracy, gradients, and capacity/
source-return accounting must be compared with the exact oracle before using it.
The exact local algorithm remains the callable construction and comparator.

## V059 molecular integration / 2026-11-18

Direct user steering: continue construction, integrate multiple directions, and
start more often from molecular mechanisms. The callable integration combines
H-derived history, molecular processing and reversible anchoring, territory
orientation, nonlinear shared destination competition, and physical capture.

### Molecular operation and original-source transfer

Muller et al., PLOS Computational Biology 2024, doi:10.1371/journal.pcbi.1012059,
models nuclear synthesis/removal and cytosolic loss from fractionated labeling
time series. Read the original two-compartment section, fitting Methods and the
complete `negloss_nuc`/`negloss_cyt` functions in author repository
`IMSBCompBio/mRNAdynamics`, `helper_functions.R` blob
f636dfba62e0cb52c3615c1d8fc7ecd508a0b8ba. Their fitted nuclear removal combines
export and nuclear degradation. Their stationary labeling experiment and reported
rates are not our training inputs. Source:
https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1012059
No full-paper/supplement/repository completion or author replay is claimed.

Arceo et al., PLOS Computational Biology 2022, doi:10.1371/journal.pcbi.1010413,
provides a second original direction: binding competence and spatial proximity
jointly determine localization. Read the simplified discrete-state Results and
Methods narrative, including sticky/near versus nonsticky/far transitions.
Equation images, supplements and author code remain unread. Our reversible bound
state is a coarse adaptation, not a reproduction of their mitochondrial model.
Source: https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010413
TEMPOmap and Nanodynamo are additional leads; publisher fetches failed and search
snippets do not close their Methods-reading obligation.

Implemented source-associated states are precursor U, mature nuclear N, free F,
and bound B. For each H-derived program along each signed pseudo-history:

    U' = birth - (maturation + dU) U
    N' = maturation U - (export + dN) N
    F' = export N - (binding + dF) F + unbinding B
    B' = binding F - (unbinding + dB) B

The triangular U,N solves and coupled 2x2 F,B backward-Euler solve are positive.
Internal transfers cancel: sum(new-old)=dt*(birth-sum(decay*new)). The expanded
positive determinant handles equal rates and zero transfers without rate-difference
divisions. H program state jointly predicts rates; the same fields are sampled
along the same path before integration. Only F enters outgoing requests. N and B
remain at their sources; U contributes to readout through fixed
`precursor_visibility` (default zero, a mature-RNA observation choice).
The complete four-pool state is returned separately. Assay visibility must be set
from the actual assay before fitting. Rates use normalized history time and are
not identified molecular half-lives. States are effective source-associated pools,
not segmented organelles. Intracellular studies do not establish RNA trafficking
across cells in this tissue-scale count model.

### Scalable joint direction marginalization

`marginalization="laplace"` evaluates the preceding Laplace product, with work
O(Q*(E+K)) per destination for Q panels, E edges and K territories. A positive
mixture of exponentials is log-convex: its log second derivative is the tilted
variance of demand. Its midpoint log-tangent integrates below the integrand;
endpoint trapezoids integrate above a convex integrand. The tail is bounded by
f(T)/lambda_min, with lambda_min=C+D_t(s)+sum_(u!=t) min_r D_u(r).
Normalized integration uses scale C+sum_u min_r D_u(r) and a fixed geometric mesh
ending at 24. Zero capacity gives zero acceptance. This is an enclosure in exact
arithmetic; floating-point evaluation is tested, not interval arithmetic.

The lower integral under-accepts within the reported bound and returns unaccepted
mass to its source. It retains nonnegative source amounts and capacity bounds.
`accepted_mass_error_bound` sums upper-minus-lower accepted edge amounts. For
disjoint capture masks of coverage <=1 and row-normalized gene composition, total
count L1 error is <=2*efficiency*this bound. Overlapping masks additionally require
their maximum summed coverage multiplier. Temporary quadrature storage is
O(Q*(E+K)) for the current destination. The exact local and global-sign controls
remain available.

### Constructed evidence and changed predictions

`manifests/molecular_lifecycle_construction_20261118.json` records actual pulse
parameters/results. Unit production over relative time [0,1], followed by a chase
to time 2, yields the same mature total 0.73770544 under fast processing and slow
nuclear export, but mobile amounts 0.71961515 and 0.08574582. Their spatial
deposition differs. Slow maturation reduces mature readout to 0.10204481;
anchoring with slower bound loss yields mature total 0.84244726 and mobile amount
0.02387501. These are constructed distinctions between processing, retention,
amplitude and routing, not biological efficacy results.

At the recorded three-territory witness, exact accepted mass is 0.5656186426,
Laplace lower prediction 0.5656183245, actual absolute difference 3.18e-7 and
reported bound 1.83e-4 with 128 panels. A 32-territory calculation is checked
without enumerating 2^32 assignments. Seven tests pass: independent linear-system
solution, molecular balance, spatial change at equal mature totals, value/gradient
comparison, conservation/capacity, four modes, gene-query consistency and reload.
A saturated-sign NaN gradient was reproduced and repaired by evaluating log
probability on positive entries; endpoint sigmoid gradients remain finite.

```python
cfg = VirtualTranscriptomeConfig(
    genes=len(gene_ids), kinetics_model="lifecycle", precursor_visibility=0.,
    orientation_scope="territory", marginalization="laplace", laplace_panels=128)
model = VirtualHETranscriptome(cfg)
result = model.predict(image, capture, pixel_size_um, tissue,
                       territories=h_derived_integer_partition)
```

### Multi-direction integration frontier

| Direction | Shared quantity and changed computation | Status / next operation |
|---|---|---|
| Processing, export, compartment loss | U,N,F,B determine abundance and mobile supply | Integrated; two-pool control retained |
| Anchoring and stability | Bound/free exchange changes availability and persistence | Integrated effective state |
| History and local orientation | Same H state supplies rates, drive and direction probabilities | Integrated; global-sign control retained |
| Capture and competition | Mobile programs jointly request finite destinations before readout | Exact and bounded Laplace operations integrated |
| Cis-regulation/RBP/turnover | Gene identity modifies rate/anchoring classes, beyond final gene weights | Next: shared gene-rate-class mixture and matched unconstrained control |
| Paracrine regulation | Separate secreted signal changes recipient transcription | Open alternative; original Methods required; RNA is not relabeled as ligand |
| Burst correlations | Shared latent drives alter nonlinear destination expectations | Open; linear kinetics alone gives no mean advantage over mean drive |

Next: construct gene-resolved kinetic classes and shared regulation without HWG
storage expansion, starting from original cis/RBP/turnover mechanisms. Refine
quadrature where its reported error is large. Real fitting remains held; earlier
full-source reading obligations and both scientific goals remain active.

## V059: gene kinetic classes, local regulation and transit loss

Implemented `virtual_he_gene_kinetics.py`, integrated in the existing predictor.
The biological starting point is both intrinsic transcript turnover and local
regulation of the same transcript. Loedige et al., Molecular Cell 2023,
doi:10.1016/j.molcel.2023.06.021, supplies perturbation evidence and a relevant
measurement design. Read PDF pages 1,3-4 and Methods on pages 25-27 at the scope
returned by the web reader: subcellular SLAM-seq, exponential half-life estimation,
LARP1/CAF1 perturbation Results, ARE quantification and random-forest predictors.
The paper separates gene sequence-associated stability from differences between
compartments. Its measured RNA/m6A features are not H-only deployment inputs.
Original PDF: https://edoc.mdc-berlin.de/id/eprint/23599/1/23599oa.pdf
Other pages, figure pixels, supplements and HLEB author code remain open.
The Goering/eLife80040 reader returned a browser challenge; that remains a lead.
No full-source closure or independent biological reproduction is asserted.

### Exact factorization before the nonlinear operation

Let W[p,g] be the birth program's gene simplex and A[g,r] the saved gene-specific
kinetic-class simplex. Define Z[p,r]=sum_g W[p,g]A[g,r] and
V[p,r,g]=W[p,g]A[g,r]/Z[p,r]. Allocate birth b[p,x]Z[p,r] BEFORE kinetics.
The class field follows the four-state lifecycle and shared capacity competition,
then physical capture is multiplied by V. Thus sum_r Z[p,r]V[p,r,g]=W[p,g]:
adding classes does not invent additional RNA birth mass. All P*R channels compete
in one destination demand, never separate class-specific capacities.

The eight rate fields use

    rate[k,p,r,x] = base_rate[k,p,x] * exp(theta[k,r] + sum_j B[k,r,j] h[j,x]).

Here h is a low-dimensional H-only context; B is class susceptibility. The rate
order is nuclear loss, free loss, export, maturation, binding, unbinding, precursor
loss and bound loss. Class membership is fixed across the query; context changes
rates rather than changing transcript identity at each pixel. These latent
coordinates are not assigned measured RBP or methylation names. Native fitting
learns W,A,theta,B and the H maps jointly, with the existing patient-grouped loss.
No new data, sequence download or extra-supervision claim is introduced.

The spatial state costs O(P*R*H*W), while the decoder costs O(P*R*G). Count-only
inference projects to spots before decoding, so it allocates no H*W*G state.
Full-panel Z and competition precede gene selection. Checkpoint config/weights
store class membership, rates and context maps. Returned channel-to-program and
channel-to-class indices identify the expanded field rows.

Setting every class modifier to zero collapses the split operation exactly to
the single-class model, including nonlinear capacity and Laplace integration.
This equivalence is tested in all four operation modes. The distinct high-capacity
same-information comparison to retain for future fitting is an unconstrained
P*R-program lifecycle model with free H birth/rate maps and gene decoder; the
class model must earn a useful advantage over that alternative, not only over
its collapsed removal control. No real comparison has been launched.

### Survival during a feasible transfer

Optional `transit_speed_um` fixes speed in micrometres per normalized history time.
For the proposed continuous displacement, t=abs(offset)*norm(polarity)/speed and
survival=exp(-free_loss*t). This uses the source hazard held constant during that
effective journey. The amount passing geometric/path feasibility is departing
mass q0. Only q=q0*survival enters shared destination demand. Loss is q0-q and
capacity rejection returns surviving molecules to their original source.
Blocked requests never depart and have zero transit loss. Both global and local
orientation algorithms use this same order. Every channel obeys

    sum(field) + sum(transport_loss) = sum(pretransport_visible_budget).

This is an explicit one-attempt effective allocation with source return, not a
simulation of return-trip dynamics. It adds relative travel age after history;
speed and history require physical calibration before interpreting actual rates.
The default None retains the previous no-transit-loss control.

### Constructed evidence and next integration

Eleven checks pass: the previous seven plus a full explicit P*R*G oracle through
lifecycle, transit and shared capacity; collapse and saved-query/gradient checks;
a two-context gene-ratio reversal; and blocked-departure versus transit-loss
accounting. The explicit oracle verifies the compressed computation, rather than
merely checking tensor shapes. In the ratio witness both genes have identical
birth shares; opposite context effects on free decay reverse their relative
abundances before the final readout. All evidence is constructed, with no real fit.

```python
cfg = VirtualTranscriptomeConfig(
    genes=len(gene_ids), kinetics_model="lifecycle", kinetic_classes=3,
    regulatory_contexts=2, orientation_scope="territory",
    marginalization="laplace", transit_speed_um=2.)
```

Next: derive the regulatory field from explicit signal production, tissue
propagation and receptor-limited response, retaining the current direct H-context
map as its control. Read original ligand/receptor and transport Methods first;
signal-mediated transcription must remain separate from RNA redistribution.
Continue the broader original-source queue and postpone real fitting.

## Extracellular signal uptake regulates RNA birth (PLAN 21.69)

The implementation of proposal C is in `virtual_he_signaling.py`. Given registered
H features, each channel predicts a nonnegative secretion density and each
recipient predicts a receptor capacity. Both vanish outside tissue. Program birth
is multiplied by exp(tanh(W times occupied receptors)) before gene-class allocation
and history integration. This supports activation and repression, including a
change in total production for a single program. The previously constructed RNA
life cycle, transit and capture then act on the changed production. New signal
parameters are fitted through the same observed-entry, patient-grouped count loss.

The diffusion model follows two specific operations from the original iScience
Methods. Equations 1 and 2 use extracellular diffusion, a closed outer boundary
and surface secretion/uptake. The authors describe a saturable uptake function
and solve the 3D field on a mesh. Here the section is a 2D face-connected mesh.
Effective source and capacity are predicted from H features at each pixel. A
second source, the COMMOT paper's collective transport formulation, constrains
delivery by both sender and receiver availability. This motivates the shared-site
control problem below. COMMOT uses observed molecular inputs and pairwise transport
couplings. Our forward map uses an extracellular field to generate recipient RNA.
Reading scope was the iScience mathematical model and numerics and the COMMOT
transport formulation. No source replay, supplementary review or novelty ranking
is recorded for these articles.

- [Diffusion-limited cytokine signaling in T cell populations, Methods](https://www.cell.com/article/S2589004224013592/pdf)
- [Cang et al., COMMOT, original formulation](https://par.nsf.gov/servlets/purl/10428478)

### Field and finite solve

At a pixel i, channel k satisfies the discrete balance

    c_ki + sum_j w_kij (c_ki - c_kj) + u_ki = source_ki
    w_kij = (length_k / pixel_size)^2 min(permeability_i, permeability_j).

Clearance and half-saturation each define a unit. The learned length equals sqrt(diffusivity/clearance).
For independent receptors u_k = R_k c_k/(1+c_k). For one shared receptor
family u_k = R c_k/(1+sum_l c_l), which bounds total local uptake by R.
Each iteration freezes neighboring fields and competing concentrations, solves
the local scalar quadratic exactly and uses the nonnegative root. The zero
initial field yields a monotone lower solution. Per iteration work and storage
for field values are linear in channels times pixels. Training through T iterations
retains intermediate values for backpropagation. The default budget is 48.

The solve returns its residual. With independent receptors, unit clearance,
monotone uptake and the discrete maximum principle bound concentration error
in each channel by its maximum absolute residual. For shared sites, the uptake
Jacobian has nonpositive off-diagonal entries and nonnegative column sums.
Together with symmetric conductance this gives a unit column-dominance margin
for the integrated Jacobian of the balance equation. Thus the joint concentration
L1 error is bounded by the residual L1 norm. The bound concerns the exact
discrete steady state in exact arithmetic. Evaluate it at each physical
resolution since 48 iterations can be inadequate when length/spacing is large.

### Equal-information controls and use

- `direct` uses the existing image-driven transcription program.
- `local_receptor` computes the same nonlinear response without spatial exchange.
- `diffusion_readout` permits tissue diffusion with receptor readout but removes
  receptor consumption from the balance.
- `graph_context` learns signed features and receiver mixing gates on the same
  tissue edges. Its parameter shapes, channel count, length parameter and number
  of propagation iterations match the independent-site `paracrine` arm.
- `shared_receptor` makes multiple channels compete for one receptor pool.
  These latent quantities model effective tissue responses. H-only inference
  supplies neither named ligand measurements nor molecular pathway identities.

To combine the operators, construct a VirtualTranscriptomeConfig with
`kinetics_model="lifecycle", kinetic_classes=2, orientation_scope="territory",
marginalization="laplace", signaling="shared_receptor"` and call `predict` with
the H image, pixel spacing, capture geometry and H-derived territory partition.
Existing saved configurations default to `direct`.

The [constructed receipt](../../manifests/paracrine_construction_20261118.json)
records the three-pixel source/consumer/receiver example and raw-image predictions.
A middle consumer reduced distal occupied receptor from 0.139853 to 0.106556.
An impermeable middle pixel eliminated the distal response. With the first
source fixed, adding a second competing signal reduced the first receptor
response from 0.381966 to 0.190983. Independent dense Newton and analytic
solutions checked concentration and error bounds. In a separate raw-image
example the recipient's maximum count change was 3.86e-5 with the paracrine
arm, zero with direct input and 1.95e-6 with graph context. Those magnitudes
depend on constructed weights and do not rank predictive accuracy.

Sixteen focused tests pass, including gradients from the native loss, saved H-only
reload, gene subsets and RNA mass accounting under joint multi-territory capture.
Patient-level gain and pathway identity remain open. The next molecular question
is whether delayed receptor adaptation creates a history-dependent RNA response
to identical terminal signal levels. The fixed-receptor model provides its
same-information control. Real fitting remains deferred.

## Receptor adaptation and time-aligned transcription (PLAN 21.70)

H predicts the final secretion logits and two bounded spatial coefficients of
the temporal basis (1-t) and 4t(1-t), with t in [0,1]. The basis functions vanish
at the endpoint. The inferred source history is anchored to the registered
tissue section. Both RNA path directions therefore share the same extracellular
field in each phase. Learning uses the patient-grouped native count loss.

For responsive capacity R, baseline R0 and bound signal O, use a delay state
M following dM/dt = a (O/(1+O) - M). A shared receptor receives total occupied
signal over its channels. Capacity follows dR/dt = b (R0 exp(g M) - R), where
a,b are positive and g is signed and bounded. A midpoint update solves the
field with provisional capacity, then uses the midpoint response for transcription
and the interval updates. Each relaxation step uses its closed-form exponential
weight. RNA integration resolves an integer number of substeps in each phase.
At each spatial path midpoint the algorithm samples the product of local birth
and the chronologically corresponding transcription gain. Reversing a path
changes the sampled tissue, while birth phases remain ordered from past to present.

The source is the iScience model's receptor feedback equations 4-6 and delayed
response construction. It supplies the fast extracellular/slow receptor coupling
and sign-dependent regulation. Our exponential target and two H-conditioned
temporal basis functions are modeling choices in normalized time. Source
reading in this phase covered the receptor dynamics and delayed feedback
formulation. Assays measuring ligand time courses or receptor abundance would
be needed to assign a physical history to the latent quantities.
[Original study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11639737/)

Set `receptor_history="feedback"` with `signal_phases` and `signaling="paracrine"`
or `"shared_receptor"`. Three same-input controls are executable. `"fixed"`
advances the same secretion schedule at constant capacity. `"readout_only"`
adapts the responding receptor while extracellular consumption uses R0.
`signaling="graph_context"` with feedback uses a signed spatial feature,
delayed feature energy and an adaptive neighbor mixing gate. It has identical
parameter shapes, temporal basis, phase count and propagation iterations to
the independent receptor model. Existing checkpoints default to steady signaling.

The early/late pulse witness fixes integrated dose, terminal source, and (for
readout-only adaptation) terminal concentration. At slow delay/receptor rates
(1,1) the early-minus-late response was +0.015304. At (3,2) it nearly canceled
(+0.000632), and at (8,8) it reversed (-0.252829). In all three settings mature
RNA was higher for the early pulse under the recorded lifecycle. Endpoint
occupancy and accumulated mature counts can therefore favor different exposure
orders. In a three-site corridor, middle-site adaptation altered distant uptake
from 0.158675 to 0.145813 only when the adapted receptor consumed extracellular
signal. DOP853 provided the independent continuous-time reference. Maximum
terminal state error dropped from 0.001301 at eight phases to 0.000090 at 32.
These are normalized, constructed witnesses. Each phase's spatial residual
certificate applies to its fixed supplied receptor state. Time integration error
and unmeasured source history remain distinct.

A separate analytic derivative exposed a pre-existing error at the scalar
quadratic's exact branch tie. At source 2, unit clearance/capacity/half-saturation
the implicit derivative is 0.853553; the old absolute-value subgradient gave
0.353553. The rationalized expression now carries the selected branch derivative.
The focused suite passed 22 tests, including chronological path sampling,
positive/negative-order contrasts, gradients and predictor persistence.
[Numerical receipt](../../manifests/receptor_history_construction_20261118.json)

## Tracing mature counts to RNA birth time (PLAN 21.71)

`model.predict(..., trace_birth_phases=True)` adds a passive label at birth.
The four compartment transitions, decay, mobility and transit loss apply the
same coefficients to all birth cohorts. Directional mobile pools retain their
labels throughout a single shared capacity allocation. After averaging the
orientation hypotheses and projecting onto physical capture windows, the result
contains `birth_phase_counts[phase,spot,gene]` and normalized time edges.
Phase-specific transit loss is also available by kinetic channel. Default
inference retains its original state size. Opt-in tracing multiplies spatial
pool and routing channel work by the number of phases. Count-only tracing uses
the same program-to-gene projection after capture.

For the same image and predictor, summing cohorts commutes with linear kinetics
and capture. A nonlinear destination accepts each edge in proportion to its
request using the total demand from every birth cohort. Because the acceptance
coefficient is common, summing the tagged accepted amounts returns the original
accepted amount. At each destination this holds inside each orientation
configuration, hence also after exact or Laplace averaging. Under Laplace
averaging all labels share the constructed quadrature rule. Sparse capture, gene
subsets and gradients of the summed prediction were checked against the untagged
predictor. An independent one-pixel decay calculation checked the individual
phase values. Steady models use the existing integration grid for the tags.

The transferable operation is source tagging from atmospheric transport.
Wind et al., GMD 2020, Section 2, defines and advances local source fractions
through split operators. We carry birth-time-specific molecule amounts through
compartments and a common nonlinear acceptance decision. With two unit requests
and one unit of capacity, each birth cohort contributes 1/3 to the target.
Removing either request changes the target by 1/6 because the other can then
occupy more capacity. This quantifies the distinction between tracking an origin
and changing production. Reading covered the source-fraction definition and
method narrative, with no author code execution.
[Original source-tagging method](https://gmd.copernicus.org/articles/13/1623/2020/)

In the fast-adaptation witness (rates 8 and 8), early and late pulses give
terminal occupancy 0.313468 and 0.566297. The respective mature RNA due to
first-half birth is 0.627881 and 0.326413. The second-half contributions are
0.214014 and 0.397209. Earlier production contributes an additional 0.301468
to final counts, overcoming a 0.183195 reduction from later production.
The net difference is 0.118273 in these constructed units.
[Birth-phase receipt](../../manifests/birth_phase_construction_20261118.json)

The integrated stochastic extension is documented in [Promoter switching and native means](promoter_switching_20261118.md).
