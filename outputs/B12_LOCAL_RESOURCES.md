# B12 local resource audit

Captured on 2026-09-24. This read-only snapshot covers the project-registered data and encoder paths plus the current Python runtime and host hardware. It includes no model fit, GPU tensor allocation, throughput benchmark, installation, or server action.

## Runtime and hardware

The active interpreter is Python 3.12.5 at `C:\Users\fsy\AppData\Local\Programs\Python\Python312\python.exe` on Windows 11. `src/server_preflight.py` completed with exit code 0 in a 20-second timeout wrapper. It reported PyTorch 2.6.0+cu124, CUDA build 12.4, `cuda_available=true`, and an NVIDIA GeForce RTX 4060 Laptop GPU with 8,585,216,000 bytes reported by PyTorch (about 8.0 GiB; compute capability 8.9).

At 2026-09-24 14:46:06 UTC, Windows reported an Intel Core i9-13900HX (24 cores / 32 logical processors), 16,858,472,448 bytes total RAM and 5,995,446,272 bytes available, with 339,014,074,368 bytes free on C:. WMI's `AdapterRAM` field reported 4,293,918,720 bytes for the NVIDIA adapter, which disagrees with PyTorch's device property; the CUDA runtime value is recorded above. These are point-in-time capacity readings, not performance measurements.

| Package | Installed version | Import check |
|---|---:|---|
| torch | 2.6.0+cu124 | Passed through the read-only preflight |
| torchvision | 0.21.0+cu124 | Passed |
| transformers | 5.15.1 | Import did not finish within 25 seconds; runtime usability remains unverified |
| timm | Not installed | Module and distribution absent |
| Pillow (`PIL`) | 12.3.0 | Passed |
| NumPy | 2.4.6 | Passed |
| SciPy | 1.16.3 | Passed |
| pandas | 2.3.3 | Passed |

Package versions were read from Python distribution metadata. Imports were attempted only for the listed modules; the `transformers` timeout was terminated, not retried. No environment-variable or credential values were inspected.

## Registered local inputs and model assets

The HER2ST B1 development input remains present under `data/HER2ST/85df7411b987a7dec3feff9718b869a7a82091ec/B1/`: `B1.tsv.gz` (657,516 bytes), `BT10737_C1_HE.jpg` (4,850,462 bytes), and `B1_selection.tsv` (10,794 bytes). The registered acquisition record is `manifests/her2st_b1_acquisition.json`; this is one source patient (B).

The registered B12 ST-Net structural probe for source-patient label BC23287, section BC23287_C1, is now present under `data/STNet/mendeley_v5/`: `BC23287_C1_stdata.tsv.gz` (1,190,431 bytes), `HE_BT23287_C1.jpg` (4,243,483 bytes), and `spots_BT23287_C1.csv.gz` (2,984 bytes). Their SHA-256 values match the declarations in `manifests/public_probe_b12.json`. The probe input is one source-patient label and is not an independent-patient cohort.

The declared Phikon checkpoint directory `data/encoders/owkin-phikon/057cc0295895c2df3dd7681a89680da6015cbefe/` is absent. `manifests/resources_b07.json` records a metadata-only 345,579,424-byte weight declaration; it also records that weights were not downloaded, institutional use authorization and pretraining overlap were unresolved, and no small precomputed embedding bundle was confirmed. The project data folders and registered paths were checked; no broader cache or disk scan was performed.

## Local feasibility

- **CPU spot-crop preprocessing:** Feasible for the bounded, registered section input using the verified Pillow and NumPy imports and the available CPU/RAM. The original coordinate-to-image and physical-support contract still governs scientific use. No crop batch or throughput measurement was run.
- **Frozen pathology encoder extraction:** The hardware path is available: CUDA is visible to PyTorch and torchvision imports successfully. A project-ready Phikon extraction path is not established because its checkpoint is absent, `timm` is not installed, the `transformers` import timed out, and license/overlap review remains open. A small inference pilot can be considered after those dependencies and permissions are resolved; no throughput or whole-cohort capability is claimed.
- **Modest ridge fitting:** NumPy and SciPy import successfully, so a small in-memory ridge calculation is locally supportable. No registered multi-patient feature matrix is present, and no fit was run. The current HER2ST B1 and ST-Net probe each represent one source-patient label, so they cannot establish patient-held-out performance.

## Server trigger

No server task is established by this audit. The B12 identity/absorption gate and the lawful representation, source-independence, physical-support, and patient-role decisions must first produce a ready real-data R0/R1 task. If that frozen task requires multi-patient encoder extraction or fitting beyond a measured local pilot's time, VRAM, or storage limits, register the exact input hashes and roles, encoder and preprocessing dependencies, target machine, time/storage budget, output contract, and stop rule before requesting server execution. The current 8-GiB CUDA device and this one-section probe do not establish a server need.