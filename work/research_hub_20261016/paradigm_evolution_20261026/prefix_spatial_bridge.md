# A derived spatial evidence bridge from retained native-crop prefixes

2026-10-26 / D394 / source-and-metadata construction only. Owner: molecular_paradigms. This file is the exclusive new write. S source/checker remain frozen and unexecuted. No scientific tensor/header/payload, pixel decode, encoder, fit, test, bank hash, restore, installation, server, download, deletion or Git change occurred.

## Conclusion and exact scope

A **new canonical-reference-crop-conditioned statistical measure** is conditionally feasible without rerendering images or running the foundation encoder. Define genuine disjoint image-coordinate integration supports independently of the overlapping cached crop supports, and construct their image evidence by an explicit geometry-only map from the retained contextual patch tokens. This produces a new, auditable descriptor recipe; it does not turn old crop rows or tokens into pre-existing cells/atoms. The mathematical bridge below is complete. Current metadata does not yet establish a usable loaded bridge: exact coordinate/side reconstruction and selected payload integrity/admission remain future dependencies.

The stronger claim of a capture-independent function of the full raw image is not supported by this route. Its information inventory was sampled around a fixed set of native reference locations and its covered integration domain is derived from that inventory. Holding this canonical inventory fixed makes later query subsets coherent. Changing the reference locations, crop inventory or domain changes the fitted input function even if the underlying JPEG is the same. This is a named statistical model, not a calibrated physical capture inverse, finer assay truth or tessellation-invariant field.

M/F E0 native-prefix routes remain independently useful; nothing here blocks them. S would receive actual new disjoint supports and derived evidence through a NEW producer. The current `LoadedPrefixCase.as_evidence` deliberately admits only native_index and must not be bypassed by changing its source_kind label.

## 1. Fresh actual-source and metadata evidence

Read `existing_image_information.json` in this directory, selected JSON fields of the original D353 bank/study metadata, input-manifest dimensions, and operative producer code. Crucially, the crop/selection routines were also read from the recorded D353 executed commit `df6bdf73614594b80e30d9f93b4c7c0e9081390f`, not assumed equal to a later source. Scope: `native_response_optimized_v001/adapters.py` H intake, `imaging.py` rendering/prefix/cache members, `source.py` HCase metadata, and the new common cache/evidence interfaces. No source functions were imported or called. Original selection numeric rows were not read/recomputed in this turn.

| Required fact | Actual evidence and remaining boundary |
|---|---|
| Prefix meaning | Original Kaiko ViT-B/16 prefix is patch_embed + positional embedding + norm_pre + blocks0..10, before block11. Each local/context sequence has197x768 float32 entries: CLS plus14x14 spatial tokens in row-major y-then-x order. Patch tokens are already whole-crop contextual activations. |
| Source information | Producer takes HOnlySession, renders local/context views, saves both complete sequences and discards resident RGB. No RNA enters this prefix generation. RNA-trained later role-tail weights are separate artifacts and are not used by this bridge. |
| Reference coordinates | Original selection rows require x,y,pixel_x,pixel_y. Native IDs are int(float(x)) x int(float(y)), truncating toward zero, in original row order. pixel_x/pixel_y are the crop centers in the source image frame. Actual numbers reside in pinned selection TSVs, not the bank's small geometry array. |
| Nominal crop side | Unless an explicit side_pixels was supplied, the executed adapter takes the median of Euclidean pixel distances for existing +x/+y lattice neighbors, then Python round (ties-even) and requires integer side>=1. The code does not explicitly discard zero distances, despite the recipe label containing positive. Reconstruction must follow code exactly. Exact per-case side is not present in the inspected bank/study identity fields. |
| Local/context boxes | Local B_j=[cx-s/2,cx+s/2] x [cy-s/2,cy+s/2]; context Bc_j=[cx-s,cx+s] x [cy-s,cy+s]. Sampling uses nominal boxes even at image boundaries. Context therefore has twice the side, not twice the area. |
| Render coordinates | Each224 output sample is at x0+(u+.5)*side/224 in edge coordinates; grid_sample uses align_corners=False/bilinear and the corresponding pixel-center offset. Local token k=14*iy+ix maps nominally to a side/14 rectangle; context token rectangles have side2s/14. This is a geometric token assignment, not a claim that the prefix activation has only that receptive field. |
| Padding | Rendering subtracts white1, grid-samples with zero padding, then adds1 before (rgb-.5)/.5 normalization. Outside-image portions are white padded; transformer tokens remain present/nonzero and can influence every other token through attention. |
| Local clip weights | w_jk=area(P_jk intersect image)/area(B_j intersect image), summing1. They are normalized clipped-crop averaging weights, not token-presence masks, molecule probabilities or physical tissue fractions. They are not enough to recover the crop's position/side. |
| Geometry/rgb cache | geometry=[log(sum_k w_jk),valid_fraction]; the first coordinate is approximately0 because weights sum1, not a hidden absolute-area field. valid_fraction=area(B_j intersect image)/s^2. rgb has6 local/context means after the renderer's channel normalization, not a pixel replay bank. |
| Image bounds | Original input manifest records W/H for all8 images (for example A1 6954x7435, B1 9260x9912). They are metadata values; actual dimensions were not redecoded here. HCase binds image hash/geometry source but bank stores only its identity hash. |
| Current availability | Metadata/stat audit located all declared member paths or retained canonical copies, while the logical bank is incomplete. That is not current content equality, payload admissibility or complete-loader success. |
| Physical assay |200um pitch is reported historically; JPEG mpp, capture diameter, registration accuracy and physical kernel remain unverified. No100um circle, cell size or diffusion length may be inferred. |

Inspected bank `cases.A1` is the H identity string, not full HCase metadata. `study/plan.json#/identity/A1` contains H_identity, patient/source/alias labels and support_ids, but not explicit centers or side. The input manifest supplies image/selection pins, recorded dimensions and row counts. Therefore an honest producer needs a small future geometry-binding step: parse pinned selection metadata in original order, reproduce the exact side rule/override, bind reconstructed HCase geometry to the recorded H_identity, and then reconcile computed local clip fractions with admitted cached weights/valid_fraction. It must not call the old HCase constructor merely to do this if that would silently rehash/decode whole images or open counts. A pure metadata parser can be specified separately.

## 2. New integration supports, fixed before query selection

Let Dimg=[0,W]x[0,H] in the recorded source-image edge-coordinate convention. Let R be the COMPLETE canonical reference-crop inventory: ordered native IDs, original centers, exact side/box rule, local/context prefix identity and image identity. Define B_j^v for v=local/context and P_jk^v, k=0..195, as their nominal14x14 patch rectangles. CLS has no spatial rectangle.

Choose a grid origin o and pitch h in image pixels as a prospective recipe. Its cells G_a are half-open axis-aligned rectangles on that grid, with deterministic integer(row,col) IDs. h may be a fixed pixel pitch or a declared fraction of the canonical nominal crop side; these are different recipes. The latter is reference-conditioned and cannot be advertised as physical magnification. Grid boundaries need not align with native centers or native boxes. It is genuinely a different support partition.

A conservative supported domain is

    Omega = Dimg intersect union_(j in R) B_j^local,
    U_a = G_a intersect Omega, retaining exactly positive-area pieces,
    A_a = area(U_a)/Aref,   Aref>0 fixed in the recipe.

The U_a are pairwise disjoint up to boundaries, and their union is Omega. They are integration microdomains, not cells. Areas refer to actual clipped polygon/rectangle-union pieces, not the full grid square when part is uncovered. Store each footprint as a deterministic disjoint rectangle decomposition or polygon representation, including holes; centroid and area alone cannot reconstruct intersections with capture. Coordinates supplied to the common graph may be the area centroid of U_a. If one cell contains disconnected covered pieces, either retain them as one explicitly multi-piece unit or split connected pieces under a fixed rule and stable component suffixes. No graph edge should bridge an uncovered hole merely because grid indices are adjacent; adjacency comes from nonzero shared covered boundary under the chosen piece rule.

Omega is COVERAGE of the retained local crops, not a tissue segmentation mask. White background inside those crops remains in the statistical domain; no nuclear/tissue mask has been established without pixels or an independently admitted image-derived mask. Gaps between crops are coverage holes, not proved absence of tissue. Out-of-domain context can still be represented in contextual token features, but it has no independent amount support in U. Using context-union instead would be another named domain recipe with weaker local-detail coverage; it is not silently substituted.

The complete R/Omega/grid is fixed for a scene and used by both fitting and query. Requesting fewer native outputs must NOT shrink R, remove atoms, recompute neighbors, change evidence weights or renormalize shape. Unknown future reference crops and arbitrary new finer assays are outside this fitted contract. A finer h than the original token spacing merely repeats/recombines existing information and introduces a smoothness/context-assignment assumption; it does not add image resolution.

## 3. A complete geometry-only evidence map

Within each full grid cell G_a fix a T=r^2 ordered subgrid of rectangles G_at. Let V_at=U_a intersect G_at. Its area fraction

    valid_at = area(V_at)/area(U_a)

is the validity/weight of the NEW evidence location, not the old token-presence mask. Every positive-area U_a has at least one positive V_at because subtiles partition the cell. For empty V_at set valid_at=0 and all stored feature channels0. Keep positions_at as the normalized row-major subtile-center positions in the parent grid cell. The positions identify the new ordered evidence lattice, while actual cropped footprint pieces are separately persisted.

For each view v and nonempty V_at, define geometric overlap coefficients

    a_at,jk^v = area(V_at intersect P_jk^v intersect Dimg),
    R_at,jk^v = a_at,jk^v / sum_(j',k') a_at,j'k'^v,
    z_at^v = sum_(j,k) R_at,jk^v * prefix_j,1+k^v.

All sums use the same complete R, with deterministic reference-ID/token ordering. Since Omega uses the local union and each context box contains its local box, both denominators are positive in the mathematical model. Actual zero/nonfinite denominators are errors in geometry/admission, not permission to invent tokens or impute from RNA. CLS is excluded from this spatial assignment; it may supply a separate declared crop-context channel, never a zero-area atom.

This R is a sparse row-stochastic linear map from contextual embeddings to new contextual descriptors. It can be computed by rectangle intersection plus union-footprint decomposition, with no foundation forward, pixel decode or count access. It is NOT an exact area-average of a uniquely defined continuous tissue feature: areas covered by more overlapping reference crops contribute more terms. That is an explicit sampling/overlap-density weighting of contextual evidence. Either append coverage multiplicity and crop-scale metadata as channels or choose an exact pointwise partition-of-unity variant below; do not claim duplicate-invariant physical averaging for this simpler map.

A useful optional geometry-only correction defines n_v(x)=sum_j 1[x in B_j^v intersect Dimg] and instead uses

    Rtilde_at,jk^v = area(V_at)^(-1) integral_(V_at intersect P_jk^v intersect Dimg) 1/n_v(x) dx.

Its rows sum1 and it gives an actual area-average of the reference-context feature field f_v(x)=sum_j prefix_j,k(x)^v/n_v(x). It requires the exact coverage overlay, which can cost materially more than pairwise overlaps. It remains a contextual-feature construction, not a pixel/RNA measurement. These are two explicit operator choices with different computation, not a silent post-normalization change. Exact duplicate reference boxes with identical source identity should be deduplicated by a declared rule; multiple distinct contextual views are not independent observations.

Retain local and context scales separately. A lean common-interface output is

    values[A,T,Fderived] = concat(z^local, local_geometry_channels),
    halo_values[A,T,Fderived] = concat(z^context, context_geometry_channels),
    valid=halo_valid=valid_at,
    positions=halo_positions=normalized_subtile_positions.

Fderived can be768 plus a fixed ordered geometry-channel inventory: overlap denominator/covered-area ratio, number of contributing reference views, local-versus-context scale marker, weighted relative crop-center offset, and a known-support indicator. All channels are geometry/H-derived and fixed by recipe. Local/context use the SAME channel schema; absent optional side channels have an explicit knownness channel, not an implicit zero interpreted as measured. Reference CLS or6-channel means may be separately weighted into additional context channels if prospectively specified, but are not required for this bridge.

Old clip weights are not multiplied into R again: that would double-apply clipping/normalization and introduce a different estimator. Their role is future admission/reconciliation of geometry and optional explicitly named metadata. Old cached padding tokens must not be zeroed before deriving the field merely because w_jk=0: those tokens existed in the transformer's attention. Spatial assignment excludes a fully outside-image patch because its physical intersection is empty, while its influence already embedded in other tokens cannot be removed. This limitation is preserved, not silently called padding-free local information.

## 4. Capture remains a separate declared statistical convention

Choose a canonical native-bin weighting function w_i(x;chi) from original native center geometry and an EXPLICIT convention chi. A simple admissible first convention uses the clipped nominal local square B_i as a weighting region:

    w_i(x)=1[x in B_i intersect Dimg],
    C0_ia=area(U_a intersect B_i)/area(U_a).

This is a dimensionless integration weight, not a claimed physical molecular capture probability. Crops can overlap, so sum_i C0_ia may exceed1; declare capture_kind=dimensionless_weight. Each native row is positive because Omega includes its original local box. Captured relative area is kappa_i=sum_a C0_ia A_a=area(B_i intersect Dimg)/Aref. The square is an observation-model convention, not evidence that real HER2ST captures a square of that size. A row-normalized average would be a different operator and should not be silently substituted for amount integration.

A prospective sensitivity can vary square widths or another explicitly specified pixel-coordinate footprint. Width<=the reference local square remains covered by Omega; a larger footprint must either use an explicitly expanded adequately supported domain or be declared truncated to Omega. Missing outside-domain mass cannot be fabricated. Changing h, domain or chi changes a fitted model/recipe; a finite sensitivity list is not a calibrated geometry posterior and cannot be selected to rescue a failed held endpoint.

The image evidence map is independent of the numeric C0 weights once R/Omega/grid are fixed. It is nevertheless conditioned on the canonical native reference inventory that originally determined those crops and the supported domain. Call the whole object F(H;R,grid,chi), not an unrestricted capture-independent F(H). Source features use R-derived H geometry; they do not read Y. C0 then maps the newly formed positive measure, and S's whole-universe normalization remains exactly as implemented. Same-event unions of native outputs are linear sums. New finer-assay truth, changing the source tessellation, and physical event coupling outside that native inventory are not consequences of that algebra.

The independent observation contract must be `{assay_id,count_unit_id,capture_convention_id}`. A per-scene canonical_C0_id identifies an instance; dimensionless_weight identifies an operator kind; neither substitutes for the actual assay/count convention. The chi rule, width definition, clipping/domain rule and sensitivity identity belong in capture_convention_id/provenance. The current coordinated source amendment is adding this explicit target contract to M/S/F without contaminating H-only SceneEvidence. Integer-valued Y alone does not prove native units.

## 5. Exact interfaces and compatibility with the complete S operation

A future NEW producer should accept only admitted H evidence/geometry:

    PrefixSpatialRecipe(
      reference_inventory_id, grid_origin_px, grid_pitch_rule,
      reference_area_px2, domain_rule, connected_piece_rule,
      subtile_grid=(r,r), overlap_rule, local_context_channel_schema,
      source_prefix_id, source_render_recipe_id, capture_convention_id,
      fixed finite unit/intersection/output-byte limits)

    ReconstructedPrefixGeometry(
      ordered_reference_ids, centers_px[N,2], exact_side_px,
      recorded_image_size, local/context nominal rectangles,
      source_selection_pin, source_image_pin, recorded_H_identity,
      reconstruction_rule, payload_geometry_reconciliation_status)

    AdmittedPrefixValues(
      local[N,197,768], context[N,197,768],
      optional weights[N,196], geometry[N,2], rgb[N,6],
      actual selected-payload verification receipt)

The third item is NOT yet established by metadata/stat. These objects contain no count table, gene expression, target library, posterior or RNA-trained role-tail state. The new producer is a pure deterministic geometry/tensor transform after separately authorized loading; it must not invoke ImageEngine.prepare, foundation `_prefix`, RoleTail.tokens, pixel decoding or hidden source hashing.

Forward construction:

1. Check ordered reference IDs and source geometry/render identity. Reconstruct all crop/token rectangles; bind the grid/domain and exact disjoint footprint pieces. Build areas, centroids and true covered-boundary adjacency.
2. Construct sparse R_local/R_context from the declared overlap rule. The reference axis includes (original native ID,view,spatial token index), not a fictional cell label. Compute z=R times admitted patch-token matrices; set zero-valid output storage to0. Append the fixed geometry channels and relative subtile positions.
3. Compute C0 from stored actual U footprints and the separate chi rule. Do not replace footprint integrals by centroid inclusion or assign C0 from old normalized clip weights.
4. Construct new `SceneGeometry(source_kind='microdomain',unit_ids=grid-piece IDs,native_ids=original canonical IDs,unit_coordinates=U centroids,native_coordinates=original centers,areas=A,capture=C0,reference_area_px2=Aref,full_domain_id=...,canonical_C0_id=...)`.
5. Construct new `SceneEvidence(mode='ordered_tokens',values=z_local,valid=valid_at,positions=relative_subtile_grid,halo_values=z_context,halo_valid=valid_at,halo_positions=relative_subtile_grid,geometry=...,identity=...)`. Every retained atom has positive evidence weight; invalid subtiles contain zeros. Common source accepts derived contextual tokens, not only directly encoded raw patches.

Identity must explicitly name `native_prefix_to_disjoint_grid_contextual_overlap_v1` (or another actually versioned recipe), parent bank/prefix/image/selection IDs, complete reference-universe ID, render formula, grid/domain/footprint/overlap rules, channel order and clipping semantics. The provenance must say DERIVED from native-crop contextual features, not original atom cache. supervision_ancestry=image_only is admissible only for the original image-only prefix; any upstream RNA-trained tail would require its fitting-group ancestry and is excluded from the clean representative. Preserve registration_verified=False and mpp=None until independently established. `mask_recipe_id` must name coverage-domain clipping, not a fabricated tissue segmentation.

The common morphology owner confirmed that positive areas/centroids, sparse edges/C0 and an explicitly derived ordered-token route are compatible, but footprint pieces/area intersection identity must be saved by the bridge itself. The common generic geometry object cannot infer polygons from their centroids. The old native-index loader remains unchanged; this is a separate adapter with a new identity.

Downstream S remains FULL: the shared learnable ordered encoder maps the derived token grid to atom/full/captured summaries; each of L H-conditioned component states retains sender, receiver, finite-volume/contact field, configuration response and positive multigene formation. Then canonical C0 normalizes shape and the H-conditioned total basis/global coefficients produce the native mean. No mean-state substitution, fixed RNA bank or scalar-only allocation is introduced by deriving the H evidence. The bridge adds no new raw information; the downstream learned operation can still use retained token arrangement/context differently from a native head. The new model's own encoder/fit is future computation, distinct from this bridge's zero-new-foundation-forward feature production.

## 6. Finite geometry and tensor work, not a hidden large-image operation

Let N be canonical crops, A retained grid pieces, T subtiles and Q=196 spatial tokens per view. The raw source matrices have2*N*197*768 elements; no whole-image pixel tensor is required. A naive all-pairs A*T*N*Q intersection algorithm is unnecessary. Use a fixed spatial binning/sweep index of axis-aligned crop/token rectangles; enumerate only candidate intersections and apply exact rectangle/union-piece area formulas. Record candidate tests, positive intersections, footprint-piece count and sparse R nnz. Geometry complexity depends on overlap and clipping; no O(A) claim is justified for arbitrary layouts.

For simple normalized intersections, output mixing costs O(nnz(R)*768), plus sparse geometry/channel assembly. The pointwise partition-of-unity option additionally splits relevant overlap cells where n_v changes; its arrangement may grow quadratically in pathological reference layouts. Do not replace it by the simpler weights while retaining its interpretation. Prospective caps bound pieces, candidates, nnz, tokens and output elements; an exceeded cap is a declared unavailable recipe, not permission to drop references or change h after viewing outcomes.

Output size is approximately2*A*T*Fderived floats plus validity/positions and geometric footprints. Fixed evidence constructors clone supplied tensors, so admission must budget source prefix buffers, intermediate sparse products, output and immutable copies together. Produce one scene at a time and release admitted raw bundles when no longer needed. A finer grid can multiply near-duplicate evidence and quadratic local-attention work even though it adds no information. The current common default max_values may reject a large derived grid; an explicit revised bound and concrete geometry forecast would be needed, not an unannounced override.

No exact A, mapping nnz, total derived bytes or feasible h/T is asserted now because original numeric centers/side and payloads were not opened. Recorded N and source shapes permit rough symbolic bounds but not a successful hardware admission. The shared encoder's bounded CPU-to-device staging can avoid moving the complete derived bundle to the GPU; it does not eliminate CPU resident/copy costs or the S full-field cost. Later fit cost includes every new learned encoder/field/adjoint pass, separately from this one-time deterministic bridge.

## 7. Conditions still missing before this becomes an admitted input

**Geometry binding, not new scientific data:** original ordered selection coordinates, exact side/override and recorded image dimensions must be reconciled with the executed recipe and H identity. Pixel orientation was validated by the original producer; current metadata-only inspection cannot recreate that validation. There is enough source information to specify the reconstruction, but its numeric success is not yet demonstrated. The old geometry[N,2] and normalized weights cannot replace missing absolute centers or side.

**Payload admission:** the audit found logical paths and canonical copies by stat, not byte equality/usability. Loading selected local/context sequences and optional geometry reconciliation fields needs separate future authority and exact member verification. No restoration, whole-bank rehash or old loader call is implied by this derivation. The canonical mapping must resolve every requested member; missing data cannot be replaced by a pooled descriptor or a neighboring patient's token.

**Output units:** the bridge cannot establish physical capture, tissue segmentation, cell identity or RNA kinetics. The original reference selection is a declared task-geometry input; it is not newly proven to be an image-only segmentation. If its inclusion rule itself used query RNA unavailable to the target task, that is an information-contract issue requiring explicit resolution, not something a feature remapping can erase.

**Scientific usefulness:** overlap averaging may destroy distinctive local patterns, duplicate correlated evidence, encode reference sampling density or smear boundaries. Contextual tokens include remote and padding effects; assigning them to fine rectangles does not localize their receptive fields. A coarse/native model may therefore be better. Conversely, the new grid may allow structured local interactions and support aggregation that a one-vector native predictor lacks. Both are hypotheses. Current negatives and the>=20% native-count goal are unchanged.

## 8. Strong controls and the honest decision

Provide M/F controls the same complete original prefix inventory, parent identities and mapping geometry. A strong native-prefix M may use the original197-token sequences directly; it should not be weakened to the lossy derived averages to make S win. A common-grid generic positive shape head and additive multiview head should receive the SAME derived tensor/grid/C0, isolating molecular formation from the bridge. If S improves only because the grid adapter changes information pooling, that benefit belongs to the representation operation. Original versus derived inputs are different deterministic representations of the same raw information, not different cohorts or new molecular evidence.

The defensible present decision is CONDITIONAL MATHEMATICAL FEASIBILITY, not input readiness or forced adoption. The route can construct real nonoverlapping numerical supports and a lawful H-plus-canonical-geometry contextual feature map without new foundation inference. It cannot justify capture-independent whole-H semantics, new fine-resolution information, or calibrated physical integration. Its first concrete missing items are exact geometry reconstruction/binding and selected payload admission; neither is a reason to block the already valid E0 native-index M/F source paths. No execution or new study is released here.

## 9. Final source-call reconciliation and coordinated observation amendment

A further read of the ACTUAL D353 driver at commitdf6bdf73614594b80e30d9f93b4c7c0e9081390f, `profile_image_study_local_v003.py` H-geometry construction around793-825, resolves one uncertainty: hspec copies only case/patient/source/alias fields plus image/selection pins. It does NOT pass side_pixels or component_ids. Therefore this bank used the adapter's inferred nearest-lattice median/ties-even side and default section component0. The exact numeric side still requires original selection-coordinate reconstruction; an unknown explicit override is no longer an ambiguity for this bank. Bank construction precedes F-only assay authentication in that driver. Count path descriptors are carried separately, not read to generate prefixes.

The common morphology owner explicitly confirmed that the derived ordered_tokens route is structurally compatible with microdomain SceneGeometry, provided real footprint pieces and areas are persisted and the derived lineage is named. No common source was changed for this mathematical bridge, and no derived tensor was produced. Cached token geometry assignment remains contextual, not a local measurement.

Under a separate explicit root authorization, the previously unexecuted S source received ONE coordinated observation-contract amendment using the shared `ObservationContract` helper. Each S fitting scene must declare exactly assay_id/count_unit_id/capture_convention_id and match source identity. The v2 predictor saves the target separately, rejects a mismatched requested convention and returns an identified `SNativePrediction` carrying it. The standalone scorer requires matching native IDs/panel/scene/domain/C0/observation metadata and uses float64 squared residuals with math.fsum. H-only SceneEvidence stays free of RNA/target fields. The existing authored checker was updated for this interface and wrong-assay rejection; it remains unexecuted. This semantic repair does not validate physical calibration or create a new study cycle.

Source amendment and bridge assessment are separate outcomes: S's target contract can be complete while the proposed prefix-to-grid input remains CONDITIONALLY_FEASIBLE_NOT_ADMITTED. Final bridge construction has not read selection numeric rows, any prefix/weight array or pixels; future geometry/payload admission is still required.
