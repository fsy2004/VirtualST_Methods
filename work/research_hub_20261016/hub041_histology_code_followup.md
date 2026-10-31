# V041 nearest histology/code follow-up

This is NEW primary operative-code reading after the bounded integrated review,
not full recent-literature closure. Exact commits, file SHA256 and actual read
ranges are in hub041_histology_code_locators.json. Small source texts were fetched
to transient memory; no library/source was installed or vendored and no dataset,
weights or scientific job were opened. Both full goals remain ACTIVE_UNPROVEN.

Hist2ST at7480e5d1f7712282e6c96d8430684e7830517769: HIST2ST.py137-229
passes patches, coordinates and adjacency through contextual features, emits a
regression output and optional separate NB/ZINB parameters. Training combines
regression MSE, optional count loss and image-augmentation self-distillation.
Dataset.py25-115 makes the regression target library-normalized/log expression;
original counts and size factors are separate. The displayed default split holds
one named section out of a larger section list. Source-paper patient linkage must
therefore replace this splitter for our patient-grouped question. This static path
is not a claim all paper configurations leak or a reproduction of published scores.
Sources: https://github.com/biomed-AI/Hist2ST/blob/7480e5d1f7712282e6c96d8430684e7830517769/HIST2ST.py
and dataset.py at that same immutable commit.

HEST at3ddb5eaf5bd2a8133e0c0e8015816489a3d99dc3: benchmark.py281-346
fits StandardScaler/PCA on training embeddings, transforms test embeddings and
uses a regressor, then aggregates per-gene correlations across folds. Trainer.py6-42
sets ridge alpha to100/(feature width*target width) inside the function and disables
an intercept; that path does not use the supplied alpha argument. St_dataset.py81-89
applies configured normalization; the exact chosen experiment's flag must still be
recovered before a target-unit claim. Current official README describes PCA256 and
Pearson ranking, which cannot supply our raw-count strongest-reference ranking.
Sources: https://github.com/mahmoodlab/HEST/blob/3ddb5eaf5bd2a8133e0c0e8015816489a3d99dc3/src/hest/bench/benchmark.py
and trainer.py/st_dataset.py at that same commit. No numeric leaderboard result is
adopted here, and no new encoder/data acquisition is authorized by this reading.

## Changes to the current consumer

Fullfield attention/spatial message passing and distributional auxiliary learning
have operative antecedents; these are strong comparison foundations, not novelty
vetoes. Our current source's useful hypothesis is the finite shared field teacher
and its native-risk learning restriction; no method benefit follows from module
names. Keep the actually separate same-teacher unrestricted/clean contextual
operation and full2314 ridge with adequate fitting. Do not call either a faithful
published Hist2ST/HEST reproduction. Our raw observed-entry source-weighted loss,
unpenalized intercept and declared lambda/G differ from the inspected official
paths; importing their alpha or published PCC would change units/opportunity.
All preprocessing/group selection for a future comparison stays inside its actual
fitting boundary. Strongest ranking remains UNKNOWN. This updates comparator
provenance and prospective controls, not the selected mainline or the20% criterion.
