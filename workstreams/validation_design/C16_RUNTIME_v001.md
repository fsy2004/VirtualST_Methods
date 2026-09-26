# C16 local solver runtime receipt

Status: `READY_FOR_SOURCE_IMPLEMENTATION`, 2026-09-27 Asia/Shanghai. This prepares an isolated local Python runtime for the prospective C16 PSD common-moment estimator. No C16 scientific input was loaded, no optimization problem was solved, and no fixture or real comparison was run. The designer/root must separately freeze numerical options and release a finite execution card.

Runtime: `C:\Users\fsy\Desktop\VirtualST_Methods\work\c16-venv\Scripts\python.exe`, Python 3.12.5. The venv has `include-system-site-packages = true` to reuse existing NumPy 2.4.6, SciPy 1.16.3, OSQP 1.1.3 and CFFI 2.0.0 without changing the base installation. CVXPY 1.7.5, Clarabel 0.11.1 and SCS 3.3.1 were installed only under the venv from the three pinned local wheels below. CVXPY 1.7.5's official metadata requires OSQP >=1.0, Clarabel >=0.5, SCS >=3.2.4.post1, NumPy >=1.22.4 and SciPy >=1.13. Its later 1.8+ lines add mandatory packages unrelated to the selected CLARABEL path, so 1.7.5 keeps this preparation small. Clarabel additionally requires NumPy, SciPy and CFFI. The installed SCS satisfies CVXPY's declared mandatory dependency; it is not selected for the C16 solve.

| Official PyPI wheel | Bytes | SHA-256 (PyPI and downloaded file matched) | License metadata |
| --- | ---: | --- | --- |
| [cvxpy 1.7.5](https://pypi.org/project/cvxpy/1.7.5/) `cvxpy-1.7.5-cp312-cp312-win_amd64.whl` | 1,150,457 | `e8308b88b515567d7a5a5762c8e7c971692e1022a924613d808648916c20834b` | Apache-2.0 |
| [clarabel 0.11.1](https://pypi.org/project/clarabel/0.11.1/) `clarabel-0.11.1-cp39-abi3-win_amd64.whl` | 887,310 | `557d5148a4377ae1980b65d00605ae870a8f34f95f0f6a41e04aa6d3edf67148` | Apache-2.0 |
| [scs 3.3.1](https://pypi.org/project/scs/3.3.1/) `scs-3.3.1-cp312-cp312-win_amd64.whl` | 7,632,179 | `34093ab7c5ae455ee2a6e5c0c0ae990be63a3fb57e7766a3563014041fcaceb2` | MIT |

Source: official `https://pypi.org/simple` binary-only download, with pinned versions and `--no-deps`; the files are retained under `work/c16_runtime_wheels/` (9,669,946 bytes total). Installation used `--no-index --find-links` against those verified wheels and `--no-deps`. The venv currently occupies 50,759,372 bytes in 1,735 files. Both `work/` paths are reconstructible and excluded from Git; the evidence here is the small retained record.

Import-only verification succeeded for CVXPY, Clarabel, SCS and reused NumPy/SciPy/OSQP/CFFI. `cvxpy.installed_solvers()` returned `CLARABEL`, `ECOS`, `ECOS_BB`, `OSQP`, `SCIPY`, `SCS`; only CLARABEL is proposed for C16. `pip check` exits nonzero solely on inherited, unrelated base-environment issues: `faster-whisper 1.2.1` lacks `ctranslate2`, and `karateclub 1.2.2` requires `decorator==4.4.2` while base has 5.3.1. It reported no requirement failure for the C16 packages. The venv is installation-isolated but sees mutable base packages by design; the listed dependency versions must be verified again at scientific source freeze.
