# UTOPIA baseline correspondence result

The registered all-tied, all-null counterexample is reproduced by one call to the original, source-reviewed `get_adj_pvals` function. The current official commit remains `1649fbd3f480ef7c5a09eb09ab10e247be104a0c`; the cached source matches its Git blob exactly. This establishes a bounded implementation validity issue. It does not establish an effect on the authors' patient data or a new N3 method.

## Actual execution and source identity

One cluster has 1,000 calibration points and three test points. All predictions equal 0.5; all observed values equal zero; the null threshold is 0.05. Original wrapper defaults, including batch correction and its medium setting, are retained. For this fixture the calculated tolerance is zero. Strict left-rank tie handling produces the exact value 1/1001; the three BH-adjusted values are all 0.000999000999000999. At level 0.05, all three true nulls are rejected and realized FDP is one.

These deterministic data are exchangeable. Since every null is true with probability one, the example violates both a marginal joint-null validity interpretation and a conditional-on-null interpretation. It does not require an assumption that all conformal selection theorems promise conditional null validity.

Evidence: `experiments/N3_UTOPIA_CORRESPONDENCE/fixture_result.json`, its hash-bound registration and `run_fixed_fixture.py`. Exactly one original function call ran; no model, patient input, source modification or full pipeline ran. Wall time was about 0.207 seconds; CPU delta was below clock resolution and supplies no speed claim. The source remains in an ignored cache, with pinned URL and Git blob in `source_audit.json`.

The inspected [official source](https://github.com/kaitianjin/UTOPIA/blob/1649fbd3f480ef7c5a09eb09ab10e247be104a0c/UTOPIA/inference/conformal.py) ranks with strict left ties. The [confidence caller](https://github.com/kaitianjin/UTOPIA/blob/1649fbd3f480ef7c5a09eb09ab10e247be104a0c/UTOPIA/inference/confidence.py) passes each target/scale to the wrapper without overriding batch-correction or verbosity defaults; correction then occurs by cluster. A static minimum-size skip is inside the verbosity branch, but it was not tested or used to generate this result. No second fixture was added.

## Statistical and comparison boundaries

The current [UTOPIA preprint XML](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12991153/fullTextXML), PMC12991153.1, describes threshold testing with exchangeability assumed within histology clusters. The inspected code applies separate corrections by target, scale and cluster. This does not by itself give joint control over every displayed family, new-patient conditional validity, or N3's simultaneous regional-report error-proportion guarantee. Similarity of images is not proof of exchangeability.

Including equal ranks conservatively would give p=1 in this one fixture. That routine change is not a novel contribution and does not validate the complete pipeline's spatial dependence, cross-fit/model-refit correspondence, target-derived tolerance or joint selection. A fair baseline comparison must explicitly distinguish the as-released function from any justified corrected variant, with matched input information.

The cited selection theorem could not be identified from the accessed original: current XML has no reference list, and the original bioRxiv HTML was inaccessible. XML equation/index inconsistencies remain unresolved against the author PDF. No theorem is declared refuted, no missing citation is attributed to the complete paper, and no full corrected-pipeline guarantee is asserted. The independent local theorem review preserves these distinctions.

## Decision

The old analytical warning is now an executed current-source counterexample. Close this single-fixture entry. Preserve the six-attempt source budget and access limits; do not add a tuning/fixture campaign. N3 has no demonstrated superiority. The next useful evidence is whether a lawful released cross-person baseline can be reproduced and whether the implementation issue affects actual outputs; source, scale, preprocessing, patient identity and resources must be resolved before any such run. A server is not yet justified by the synthetic result.
