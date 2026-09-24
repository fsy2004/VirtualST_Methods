# D052 UTOPIA gastric N1/N2 release audit

The two paper-linked Zenodo records are openly listed under CC BY 4.0, with exact top-level file sizes and MD5 checksums. The original cross-person Figure 5 workflow is not yet reproducible from verified public inputs: the paper says its N1/N2 H&E embeddings used an unpublished in-house batch-correction method for joint clustering and model training (S22/P79). Neither release lists such embeddings separately. ZIP contents were deliberately not inspected, so their presence inside an archive is unknown.

## Record identity and file contract

| Paper role | Record and current indexed version | Paper patient label | Release title | License | Top-level bytes |
|---|---|---|---|---|---:|
| N1 training/calibration | [15164978](https://zenodo.org/records/15164978) · 10.5281/zenodo.15164978 · concept 10.5281/zenodo.15164977 | Normal sample from patient with gastric cancer | Gastric cancer Xenium sample - BS06-9313-1_Normal | cc-by-4.0 (open) | 22,602,003,911 |
| N2 test | [15164947](https://zenodo.org/records/15164947) · 10.5281/zenodo.15164947 · concept 10.5281/zenodo.15164946 | Normal sample from healthy gastric patient | Gastric cancer Xenium sample - AMS-47004 | cc-by-4.0 (open) | 22,624,715,807 |

Zenodo identifies Hwang Lab as creator of both records, each published 2025-04-09. The combined listed size is **45,226,719,718 bytes**. A public concept-record search returned exactly these two IDs as the only indexed versions at audit time; record metadata supplies no explicit semantic version. This is a dated index check, not a permanent assertion about future versions.

| Role | Top-level file | Bytes | Zenodo checksum |
|---|---|---:|---|
| N1 | BS06-9313-1_Normal__2.svs | 1,076,128,437 | `md5:ad2f78fd943aed73f699c9608089cd27` |
| N1 | BS06-9313-1_Normal.zip | 21,525,875,474 | `md5:04a7801bc7b2f891e72f0b6147591ffb` |
| N2 | AMS-47004-0_normal__3.svs | 937,951,161 | `md5:9cad5975019953e54204c99ab2c35b26` |
| N2 | AMS-47004.zip | 21,686,764,646 | `md5:d3ca626bda135da527b9b4567813cfc0` |

The two top-level listings contain only SVS and ZIP files. They do not individually list 8-µm processed transcript grids, 0.5-µm/px aligned H&E, batch-corrected features, K-means assignments, fitted model weights, calibration scores, or N2 predictions. The ZIP files may contain some of these; their manifests and content remain unknown because no raw/model acquisition or outcome inspection was authorized for D052. The checksums above are publisher MD5 values, not locally verified file hashes.

## Patient and information boundaries

The paper calls N1 and N2 normal gastric samples from different individuals, each profiled with 377 Xenium genes (P39), using N1 for both model training and calibration while masking N2 from those two steps. It also says H&E from both sections was jointly clustered; S22/P79 specifies that unpublished batch-corrected embeddings fed both joint K-means and model training. Thus the reported workflow has N2 image information in the feature/clustering path even though N2 molecular measurements are masked. A reproduction must retain that information contract and isolate any corrected baseline under the same one.

The paper labels N1 a cancer-patient normal sample and N2 a healthy-patient normal sample (S26/P91). Zenodo N2 is titled “Gastric cancer Xenium sample - AMS-47004.” The metadata does not provide a donor crosswalk, so the author-reported two-subject distinction is not independently proven, and the label discrepancy needs resolution before claiming verified independence. Two subjects also cannot supply an independent patient-level calibration study by themselves.

Both Zenodo records declare `access_right=open` and `license=cc-by-4.0`; attribution is a condition of reuse. This audit did not inspect archive-specific content or accept any additional terms. The paper XML itself bears a separate CC BY-NC-ND license, which must not be substituted for the data-record license.

## Decision and exact next dependencies

The source identity, top-level bytes, and record-level permission metadata are ready for planning. Exact original Figure 5 reproduction remains unresolved pending: (1) a ZIP internal manifest and input-to-code mapping; (2) the unpublished feature method or versioned saved N1/N2 batch-corrected embeddings plus reuse rights; (3) a donor/specimen crosswalk resolving the N2 metadata title; and (4) the fitted-resource and preprocessing configuration required to match the author pipeline. A simplified public-data reimplementation would need its own label and could not stand in for exact author reproduction.

No server is justified by file size alone. The repository resource audit records local hardware, while no native N1/N2 processing or fitting has been benchmarked under D052. The existing D051 synthetic bug is a code finding, not a real patient effect or a server trigger.

Provenance: cached paper `work/b02_benchmarks/UTOPIA_PMC12991153.xml` P39/P79/P91/P99; Zenodo API record 15164978, record 15164947 and conceptrecid search. Local request receipts and SHA-256 hashes are in `release_audit.json` and `work/n3_utopia_release/attempts.jsonl`. Three of three release-agent metadata attempts succeeded; new JSON/text cache is 18,517 of 2,097,152 allowed bytes. No dataset, model, install, fit or outcome read occurred.
