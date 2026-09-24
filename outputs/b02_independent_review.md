# B02 benchmark audit: independent static challenge

> Historical English reconstruction of the 2026-09-18 review. Reviewer label: journal_requirements. The reviewer inspected literature/b02_benchmarks.md and fixed local source caches, parsed relevant PMC11814321 XML, and neither accessed new network material nor installed, imported, or executed third-party code. This was not an independent reproduction of paper outcomes or a bias-size estimate.

## Three statements to qualify

1. The 2025 paper has a task-specific exception. Methods → Gene expression prediction says validation selects epochs and, by default unless otherwise specified, test performance selects the best of four fold models. Results → Comparing the translational potential across methods using TCGA-BRCA data says the TCGA best-fold model was chosen by validation performance. The main audit already said "default" but needed this explicit exception. Match each analysis before applying the default rule to TCGA or external results. The relationship between text passages and actual execution remained unclosed; do not decide it without evidence.

2. "Manuscript–summary-code inconsistency" overstated the record. Rmd lines 398–406, 468–476, and 538–546 retain train_fold while grouping, then drop it for a mean. Thus the code can average multiple folds present in its input. If upstream RDS had already retained only the best fold, the second step would not actually average distinct folds. Keep the observation as an unresolved link between textual description and aggregation path, and as evidence against saying every metric necessarily uses only one fold. Actual contradictory execution was not established.

3. The STP shared-ID finding was supported at the dataset.ids level, not necessarily loader traversal. base_datamodule.py lines 39–44 instantiate phase='test' at both fit and test. base_dataset.py lines 114–123 and 260–276 can produce identical ids for non-inference mode with the same metadata, the same nonempty fold, and no ref_data_dir. When fold=None, _get_ids returns all IDs instead of filtering by fold=test, which can still be the same list. base_datamodule.py lines 50–57 delegate actual loading to a policy not read in this review; identical IDs alone cannot prove identical visited spots or sample weights. The main audit's limitation to the BaseDataModule+STDataset path was appropriate.

## Findings retained

train_utils.py lines 463–509 choose by trainer.test's test_PearsonCorrCoef only when more than one checkpoint candidate exists, with a patience stop. Lines 515–524 have no such extra choice for one candidate. Lines 276–295 use mode='max', save_top_k=1, save_last=False; the main audit retained that counter-boundary. Candidate collection in lines 419–429 may append last.ckpt, so actual directory contents determine branch entry; "usually one" was appropriate.

Without actual run configurations, logs, checkpoint inventories, and a mapping to paper figures, source establishes conditional paths, not which published results used them, ranking changes, or optimism magnitude. The 2025 paper also described adjacent sections of one patient in one fold, separate training/validation/test in each round, and validation-selected epochs; these counter-details belonged next to the default best-fold rule.

The review read the relevant functions in two repositories, Rmd aggregation blocks, and two paper passages. It did not trace every subclass, loader policy, training entry, upstream RDS, historical results commit, supplement, or downstream analysis. It proposed two wording restrictions and one boundary addition, not a run-level defect confirmation, and did not edit the main audit.

The lead agent accepted all three changes: added the TCGA validation-selected exception, described paper and aggregation path as unclosed, and limited the STP observation to dataset.ids under verified settings while marking loader policy unread. No third-party code ran and no bias was estimated.