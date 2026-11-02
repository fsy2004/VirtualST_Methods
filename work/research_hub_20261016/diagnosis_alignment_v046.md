# Existing image/count correspondence diagnosis — V046

The bounded correspondence check found **no stored coordinate or row-assignment bug** on the existing A1/B1/D1 ROI108. Every bank position equals its original selection `pixel_x,pixel_y` exactly (maximum difference0). Positions are original JPEG pixels, with no normalization. All952 source IDs/grid coordinates/selection centers match the coordinate-only archive members, and all108 ROI IDs retain the same source ordering. The cached assay metadata also lists these same952 support IDs in identical selection order; all108 ROI IDs are present. Only assay JSON metadata was inspected, with original count/mask arrays left unopened.

This is a tested bookkeeping result. It does not establish the physical tissue/capture registration or explain away the observed weak spatial response.

| Case | Source rows / ROI | JPEG width×height, EXIF | Nominal local/context side | ROI center | Coordinate mismatches |
|---|---|---|---|---|---|
| A1 |348 /36|6954×7435,1|218 /436 pixels|15x20|0|
| B1 |295 /36|9260×9912,1|289 /578 pixels|10x24|0|
| D1 |309 /36|9275×9885,1|291 /582 pixels|13x19|0|

All local and context boxes are interior to the images:0/108 clipped in each role. Header dimensions match original manifest records; all images are RGB JPEG with orientation1. Header reading emitted Pillow size warnings for B1/D1 but no pixel load was performed and no safety thresholds were altered.

## Exact chain and discriminating checks

1. `adapters.py:58–126` derives support IDs by `int(float(x)),int(float(y))`, keeps original row order and takes exact `pixel_x,pixel_y` as centers. The computed adjacent-grid median pitches are218.2155879743,289.2896120400,291.4177211496 pixels; all match stored provenance. The nominal crop width rounds these to218/289/291.
2. `imaging.py:70–136` uses image array `[y,x]`, grid vectors `(x,y)`, row-major `iy*14+ix`, and same-center local/context boxes of one/two nominal pitches. `prepare:493–505` rejects EXIF orientation other than1 before historical rendering. Fresh header checks show1 for all three.
3. `d405_full_h_v039.py:102–143,230–260` binds complete source support IDs to the case-specific recovered role-member ranges. It loads `pixel_xy` directly; no normalization is applied. All216 ROI local/context row bindings uniquely cover the exact source row with matching source case identity and recipe metadata. Raw recovered prefix bytes were not opened; the historical byte proofs are reused, not independently repeated.
4. `d407_whole_histology_runner_v043d.py:54–83` finds the source row by each ROI support ID, reads both role rows at that index, and copies `f.positions[row]` into the same bank row. Fresh positions/IDs match this contract for108/108 rows.
5. `d407_minimum_data_v042.py:39–44` selects the support nearest coordinate-wise grid median, breaking ties by string ID; it retains original-order supports in inclusive `[center-3,center+2]` on both axes. Recomputing this rule from selection coordinates reproduces all36 IDs per case and their exact ordering. No RNA or outcome is used in this check.

The positive-x grid neighbor is predominantly rightward and positive-y predominantly downward. Median pixel deltas for x/y neighbors respectively: A1(217.31,-1.97)/(0,218.03); B1(287.64,-2.04)/(.29,289.78); D1(291.005,-1.455)/(.58,291.03). Small shear is retained in the original pixel centers. No axis swap, flip or bank-coordinate scale change was observed.

## Remaining explanation boundary

The nominal one-pitch square is a sampling recipe, not an identified capture footprint. Independent fiducial/landmark transforms, spot diameter, scanner mpp and per-patient physical registration are absent from the inspected provenance. Without those records or an authorized landmark/pixel assessment, the possibility that captured cells differ from the tissue representation remains unresolved. The exact missing evidence is physical registration/calibration, not a missing row-ID mapping.

The renderer uses `align_corners=False`: its continuous-box samples imply input index `x0+(u+.5)*side/224-.5`. This explicit half-pixel convention has not been calibrated against acquisition-coordinate semantics. It is not by itself evidence for the large prediction failure. Local and context token grids also represent different physical extents, not registered cell pairs.

The result weakens simple stored-ID/coordinate/EXIF/edge-clipping explanations of the latest centered-response loss. It does not show that the frozen H representation preserves relevant molecular information, that correct physical co-registration holds, or that an estimator can learn transferable spatial changes. Those questions stay separate from the already verified error decomposition.

## Reproducibility and scope

The producer and full-field source hashes match the frozen distribution card. Renderer/adapter/m1 source sections are current-source interpretations (not in that card pinset); their declared renderer recipe matches provider provenance, but the original full executable closure was not rebuilt.

The paired JSON contains all108 row mappings, exact metadata/source pins, inspected source sections, header fields, pitch/axis/ROI checks, explicit missing evidence and a read-only coordinate reproducer. Actual execution used a PowerShell Python here-string with stdlib, installed NumPy for small coordinates and PIL lazy headers; initial available RAM exceeded2GiB. `np.lib.format.read_array` opened only `spot_ids.npy`, `pixel_xy.npy`, `grid_xy.npy`; the only standalone numerical file was the1728-byte coordinate payload in `positions.npy`. No embeddings, prefix tokens, weights, RNA/counts/masks or images were decoded. Model imports/fits/predictions/rendering/network/installs:0. Only `diagnosis_alignment_v046.md/json` were written; no new audit script or scientific source change.
