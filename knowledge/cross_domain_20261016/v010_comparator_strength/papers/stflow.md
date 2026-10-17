# STFlow comparator/increment reading — D217

Source: Huang et al., ICML2025, [formal PMLR article/PDF](https://proceedings.mlr.press/v267/huang25t.html).
Formal PDF SHA256 `a25a3ecbc281f6674d6561beb3fc5b26d45ccfa832514442ecdb658c02dd6908`;
reused16-page cache. Main Results4.1-4.3, Tables1-5, AppendixA-C/Tables6-13
read for this question; pp6/13/14/16 visually checked. Live official metadata
and repository verified2026-10-17. No scientific reproduction.

**Task and comparison set.** H&E features/coordinates predict a whole native-spot
expression field; reported primary benchmark metric is PCC on50 HVGs after
log1p. Inference uses generated expression state, not target RNA values; the
released test wrapper still uses label shape. Eight main baselines: Ciga,
UNI, GigaPath, STNet, BLEEP, GigaPath-slide, HisToGene and TRIPLEX. They include
recent real competitors, rather than only a weak fitted mean. STFlow/TRIPLEX use
UNI in the main comparison; AppendixC repeats BLEEP/TRIPLEX across three PFMs
and includes EGNN/E2CNN. Table3's UNI-EGNN .400 is stronger than TRIPLEX .395
on that expanded matched-encoder architecture roster.

**Actual increments from rounded published operands; higher PCC is better.**

| Endpoint / reference | STFlow / reference | Absolute PCC gain | Relative PCC gain |
|---|---:|---:|---:|
| HEST Table1 mean / best listed complete method aggregate TRIPLEX | .415/.395 | .020 | 5.06% |
| HEST / UNI frozen-feature RF | .415/.344 | .071 | 20.64% |
| HEST Table3 / same-UNI EGNN architecture | .415/.400 | .015 | 3.75% |
| HEST Table4/9 / its own no-flow ablation | .415/.405 | .010 | 2.47% |
| STImage Table1 mean / best complete aggregate GigaPath | .293/.269 | .024 | 8.92% |

These are ratios of reported benchmark means, **not mean patient-specific gain**,
raw-count MSE reduction, or unique solver effects. The headline over18% is achieved
performance relative to pathology-foundation baselines; it is not a success cutoff
or the same denominator as TRIPLEX/EGNN. Table1 retains losses: IDC .587<TRIPLEX
.606; STImage breast .404<TRIPLEX .418, brain .357<GigaPath .364, skin
.310<TRIPLEX .319, mouth .146<GigaPath .198. The article's broad dominance prose
must be read alongside these rows.

**Aggregation and fairness.** HEST uses patient-stratified k-fold splits; Table7
reports per-benchmark patient/sample/split counts (e.g. IDC4/4/4, PRAD2/23/2,
CCRCC24/24/6). STImage uses slide-level8:1:1 splitting, not established patient
isolation. Means/SD are over three seeds; benchmark-average PCC is not a
patient-level effect estimate. AppendixA states frozen PFMs, shared Adam/MSE,
learning-rate/dropout/neighbour/head searches,100epochs/20epoch patience.
Head capacity differs: Table6 STFlow1.147M versus TRIPLEX13.767M. PFMs use RF70;
the paper sometimes calls it a linear head although RF is nonlinear. Fig5 runtime
is100 inference repetitions and excludes visual extraction for all models; it
is not complete pipeline cost. These are concrete fairness provisions, with
remaining differences rather than proof of perfect matched information/compute.

**Threshold and version limit.** No prespecified minimum improvement percentage
was found in the inspected main article and AppendicesA-C. The stated PCC>.1
STImage organ-inclusion rule and20epoch patience serve selection/training, not
a useful-effect threshold. No preregistration was inspected. Live code remains
`880c2eeaa64aaf64ffcd30f3c3278bdab4ab1dbe`; earlier static review records constructor/
gene-width/sampling/checkpoint-selection discrepancies. Public-code issues do not
authenticate the paper's executed version or invalidate every published run.

**Implication.** A predeclared credible field-method tier can be the primary
utility reference, while matched architecture/ablation contrasts explain the
mechanism. STFlow supports reporting both; it supplies no common20–30% raw-count
standard. Applying it to our native-count task would require an explicit target/
readout adaptation and complete cost accounting, not copying its PCC percentage.
