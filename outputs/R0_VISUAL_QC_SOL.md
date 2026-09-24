# R0 RNA-blind structural visual review — Sol portion

Reviewed 2026-09-25 against `experiments/R0_STNET/structural_inventory_v3.json` (SHA-256 `7da722c9897259c436e8058a8bc048c68f237087c4ce104d559cf5807b968943`). This independent portion covers inventory indices **0–43 only**: 44 whole-image coordinate-overlay panels and their five deterministic crop panels were directly viewed with `view_image`. All 44 panel hashes and all 220 crop hashes matched the inventory. Individual section, patient, panel SHA-256, status, and reason are in `manifests/r0_visual_review_sol.json`.

| Finding | Sections |
|---|---:|
| Pass — coarse structural plausibility | 43 |
| Questionable | 1 |
| Gross mismatch | 0 |

**BC23903_C2 is questionable.** Its whole-image coordinate grid broadly follows the visible tissue fragment, but deterministic crop 0 (`16x16`) is predominantly uniform pale-pink slide with only a small tissue strand along its edge. The original 224-pixel crop was also viewed. This is less clearly tissue-supported than other pale sampled regions in this review, where adipose septa, lumina, or cells remain visible. A local tissue gap or local eligibility/alignment problem is unresolved. This finding does **not** establish global misregistration; conservative quarantine before RNA outcomes is appropriate under the frozen R0 protocol.

For the other 43 sections, the coordinate grids track visible tissue shapes at panel scale, and sampled crops show histologic material, including sparse adipose or stromal areas where present. No gross whole-image flip, displacement, or scale mismatch was seen. The review did not inspect RNA values or use them to assign status. A pass establishes only coarse structural plausibility of the supplied processed image/coordinates; original scanner scale, fine spot-to-pixel registration, and biological correspondence remain unverified. Inventory indices 44–67 are outside this review portion.
