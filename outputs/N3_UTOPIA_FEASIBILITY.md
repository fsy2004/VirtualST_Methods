# UTOPIA cross-person reproduction feasibility

The N1-to-N2 reproduction is not ready to run, and a server dependency is not yet demonstrated. Public raw-release metadata are identifiable, but the exact cross-person feature, clustering, prediction and configuration chain remains unresolved. No raw data, model, array outcome, installation or scientific fit was accessed in this entry.

## Released sources

| Paper role | Exact Zenodo record and top-level contents | Publisher bytes |
|---|---|---:|
| N1, normal tissue from the cancer-patient source | [15164978](https://zenodo.org/records/15164978): BS06-9313-1_Normal, one SVS plus one ZIP | 22,602,003,911 |
| N2, normal tissue from the healthy source | [15164947](https://zenodo.org/records/15164947): AMS-47004, one SVS plus one ZIP | 22,624,715,807 |
| Total acquisition if both complete releases were needed | Four top-level files | 45,226,719,718 |

Live metadata identify Hwang Lab, open access and CC BY 4.0. Current concept-record lookup returned only those indexed versions; it does not prove the absence of unindexed releases elsewhere. Publisher file names, sizes and MD5 values are in the independent release audit. These are metadata checks, not checksums verified against downloaded raw files. Paper patient labels and different accession names do not independently prove donor/block provenance. N2's release title says gastric cancer whereas the paper describes a healthy source; this discrepancy needs a donor/specimen crosswalk. The ZIP interiors have not been inspected; absence of a processed feature file at the top level is not absence inside the archive.

## Exact reproduction dependency

The paper's [S22](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12991153/fullTextXML) says its cross-person joint clustering and model fitting used an unpublished in-house feature extractor with batch correction. The verified current [README](https://github.com/kaitianjin/UTOPIA/blob/1649fbd3f480ef7c5a09eb09ab10e247be104a0c/README.MD) provides a Figure 2 within-sample demo with precomputed features; this is not the N1-to-N2 experiment. Its [demo configuration](https://github.com/kaitianjin/UTOPIA/blob/1649fbd3f480ef7c5a09eb09ab10e247be104a0c/demo/utopia_config) otherwise expects a separately obtained UNI checkpoint. Availability and permission for that checkpoint or the cross-person features have not been established here.

Native inputs include aligned H&E at 0.5 micrometers per pixel, gene counts on 8-micrometer superpixels, index maps, masks/ROI definitions, spatial-block calibration predictions, test predictions, image clusters and normalization/configuration. The inspected loader creates full float32 prediction cubes and reads corresponding truth arrays. It passes target predictions/clusters, not test molecular truth, into the inspected p-value wrapper; this is not a complete leakage audit. Exact cross-person orchestration and feature shapes remain missing.

The pinned software license permits nonprofit research use and internal modification with notice and stated restrictions. This does not supply permission for another model's weights or authorize public distribution, commercial use, external contact or terms acceptance. License notice is retained beside the source cache.

## Measured local resources and decision

The live workstation has an RTX 4060 Laptop GPU reporting 8,188 MiB total and 7,179 MiB free VRAM, about 16.86 GB system RAM with 5.40 GB available, and about 335.39 GB free on C:. This is a point-in-time observation. No complete-pipeline memory or runtime measurement exists. README timing estimates and adjustable calibration parallelism cannot be treated as this workstation's measured resource requirement.

Therefore do not start a server or download the 45.23 GB release yet. First resolve the archive inventory and whether it supplies the specific missing derivatives. A bounded central-directory byte-range read can inspect ZIP member names/sizes without reading scientific arrays or acquiring the complete archives. If the required cross-person artifacts are absent or unidentifiable, close the exact-reproduction route as unresolved and label any later alternative pipeline as an adaptation. Retain the verified tied-score implementation issue without claiming real-patient harm or an N3 advantage.

Evidence is under `experiments/N3_UTOPIA_FEASIBILITY/`: independent release metadata, root input/source audit, local resource snapshot and the final entry receipt. This is source/resource feasibility only; the two sources cannot supply a patient-level calibration cohort.
