# Job 3 local CoPIR and geometry handoff

## Assumptions & Choices

| Item | Implementation and operating choice |
|---|---|
| Fold inputs | Job 3 supplies its ordered fit-only gene panel, full native depths, frozen anchor, H&E projection, raw-CLS six-neighbor graph, and fit-only SSIM ranges and gene Laplacian. Labels are native-library log1p-CP10k. All banks and objectives use donor IDs and equal section weights within donor. The bank is rebuilt after each optimizer update. |
| CoPIR | The Wave-2 card's top-three Cauchy retrieval uses fixed reference H&E means and stable donor-ID ties. An explicitly supplied donor descriptor can average several query H&E sections. The component projection and reported map use FP64. The default learned moment solves and graph losses use FP32. The boundary guarantee applies to the contextual update. The separate contact update has a per-gene cap of 25% of the anchor edge norm. |
| Optimization | The Wave-2 objective uses the bilateral U-statistic, pair-mass-preserving single-UMI PURE, native MSE, PCC50/PCC250, signed edge cosine, two-hop Graph-SSIM, donor V-REx, and its supplied mapped gene Laplacian. The caller uses donor-disjoint episodes and can select gates on the predefined validation grid. The CPU regression seed is 13022. |
| Adaptation | Use rank 8 and scale 16/8 for the final 8 Midnight and 6 Phikon Q/V blocks per the Wave-3 request. This yields 589,824 LoRA scalars and 521 trainable CoPIR scalars. The interface uses frozen BF16 base weights, FP32 adapter parameters, BF16 autocast and non-reentrant checkpointing on the selected blocks. Use the same inverse-eighth-power attention in adapted and frozen matched arms. The strict path targets the checkpointable Transformers DINOv2 API exercised in 5.15.1. |
| Xenium frame | The official CSV maps raw H&E pixels to morphology pixels. Invert all three homogeneous rows after validating the affine form. Standard-window sampling uses level-0 bilinear interpolation at output pixel centers. For the legacy centroid-parent protocol, normalize exact polygon/token intersections within each parent. Invalid, absent, and zero-intersection polygons are excluded and counted. This protocol conditions on vendor-defined measurement support. |
| HD frame | Use paired full-resolution centers and the Feature Slice spot-to-microscope affine where present. The base-bin origin defaults to the documented aligned indexing convention and is explicit in the loader. Without metadata, fit from measured centers and verify held spatial blocks. Check registered centers at both scales. Thresholds are 0.25 fine-bin pitches at P95 and 0.5 at maximum. The signed column/row basis determines the assay-oriented pixel grid. |
| Caches and token pitch | Aligned cache entries compare the full transform arrays and WSI identity directly and use the `assay_frame_v1` suffix. Build capture weights with the encoder's own grid size, 16 for Midnight and 14 for Phikon at 224 pixels. Token pitch is capture width in µm divided by grid size. |

## Local entry points

`CoPIR.make_bank` builds fit-side sufficient statistics. `CopirObjective.saddle` provides the loss and dual constraints for an external two-pass encoder replay. `CopirObjective.fit_step` is the single-tape fitting path. `CoPIR.forward` consumes only the H&E field and fitted bank. `SupportBank.state_dict` serializes the deployed statistics.

`attach_dual_lora` attaches adapters to the already loaded backbones. `encode_lora_batch` emits differentiable official readouts from registered RGB microbatches. The runner supplies the fitted 64-D projection, selected batch size, and supervised training schedule. The existing S0 real-image runner passes `SuperResSlide.patch_to_he` to WSI reading and caching.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m unittest tests.test_copir_and_affine -v
```

The local checks certify software behavior on CPU fixtures. Real-slide registration against independent landmarks, held-patient performance, and 96 GB memory utilization are Job 3 measurements. The project manifest includes local STNet and HER2ST. The Wave-2 card records native STNet sparsity of 89.19%, a 7.18-fold donor-median library-depth range, and patient- and gene-level errors that motivated the paired MSE and edge objectives. The HD metadata layout follows [10x Feature Slice H5](https://www.10xgenomics.com/support/software/space-ranger/3.0/analysis/outputs/space-ranger-feature-slice-h5).
