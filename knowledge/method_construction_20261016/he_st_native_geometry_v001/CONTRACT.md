# Global image-bag geometry component v001

Status: source and focused synthetic checks complete; no real card, data intake,
pixel rendering, learning, physical capture model or selected mainline.

Canonical API:
`virtualst.he_st_native_geometry_v001.build_geometry(...)` accepts source/image
identity strings, integer image width/height, explicit ordered support IDs, raw
finite image pixel (x,y) centers, integer window side L, P=14 by default and
context_scale=2 only. Centers must lie in [0,W) x [0,H). No RNA, masks, panel,
feature arrays, image files or fitted state enter the API.

The origin is (0,0). Nominal disjoint L-by-L windows contain P-by-P equal
nominal subcells, allowing fractional raw-pixel endpoints. Each positively
intersecting atom has numeric global (gy,gx), exactly one owner (wy,wx), a
zero-based local spatial-token index and a nominal-center context token index.
The latter is row-major with each axis floor((P+2*t+1)/4), including boundaries.
Only atoms needed by at least one bag are created; no image-wide grid is built.

Each support's side-L square is clipped to the image. The sparse coefficient is
the positive atom/bag intersection area divided by that CLIPPED BAG'S area.
This is explicitly an IMAGE-BAG AVERAGE. Row sums are checked at the declared
tolerance (default 1e-12); coefficients are never post-normalized. Identical or
overlapping bags share atoms and do not create statistical independence or
duplicate field rates. Actual selection pixels are used directly, without an
integer-grid affine snap. All H-only positions, including those without RNA,
remain legitimate geometry inputs.

`geometry.operator` is the unchanged canonical
`virtualst.he_st_measure_v001.operator.SupportOperator`, not a copied class.
Its COO data are CPU float64 and use the original accepted forward/adjoint.
Support order is input order, atom order numeric (gy,gx), window order numeric
(wy,wx), and full COO order (row,col). Each `WindowGather` exposes global
columns, local/context spatial indices and partial COO rows/gather-columns/
values. Partial windows may have empty native rows; they are deliberately NOT
constructed as invalid SupportOperators. Sum partial COO contributions to get
the full native operation; preserve COMPLETE attention sequences before gather.

Feature views use nominal local boxes and centered side-2L context boxes;
source boxes may extend outside the image. White padding is declared as RGB
(255,255,255), and local/context source-unit padding extents are explicit.
Measurement atoms are separately image-clipped. Context supplies features only.
This package does not sample pixels. The caller must freeze nominal-box pixel
sampling, output dimensions, interpolation backend/version and transforms before
a real card. No scanner MPP, capture diameter/area, molecular mass or fine/cell
truth is asserted.

JSON schema `virtualst.he_st_native_geometry.image_bag.v1` stores H-only input
state and reconstruction identities. `geometry_from_json` rejects duplicate/
unknown fields and nonfinite constants, reconstructs arrays/gathers/operator,
then compares all declared conventions and identities. Array schema
`virtualst.he_st_native_geometry.arrays.v1` is exposed by `arrays()` as immutable
numeric arrays; its fingerprint includes sorted field names, dtype, shape and
little-endian C-order bytes. No pickle is used. Geometry identity includes
ordered support/image/source inputs and derived array/operator identities.

Default resource guards: 4096 supports, 250000 atoms, 4096 active windows,
1000000 positive COO entries, 2000000 candidate intersections, 128 MiB retained
numeric-array upper estimate, and 32 MiB JSON. Python object/RSS size is not
claimed to equal the numeric-array estimate. Inputs are dimension-bounded to
2**31-1 and P to64. Caps are software guards, not proof of real-data readiness.

Focused evidence: one expected missing-implementation import failure followed
by one completed 14-test synthetic invocation, 0 failures/errors, one CPU,
8.047 s outer. Tests independently enumerate tiny rational atom grids, compare
sparse/window operations and one autograd primitive, check immutability/reload,
odd-L context mapping, partial/border areas and large-image no-grid allocation.
There were zero models, optimizers/updates, pixel/RNA/feature decodes or base
weight loads. These checks establish only this component's tested behavior.
