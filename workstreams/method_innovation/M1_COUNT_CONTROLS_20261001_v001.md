# Matched count-field controls v001

2026-10-01 Asia/Shanghai. Status: implemented S4 computational controls; no scientific comparison or RNA input. Core/scientific card/Git owner: root. Requested/accepted gpt-6.1-sol / ultra, no fallback; separate runtime identity unavailable. Sources: [candidate implementation](../../src/m1_count_field.py), ordinary logistic regression, signed weighted Haar contrasts, binomial likelihood and ridge least squares. This is independent project code, with no external implementation copied or new-method/coverage claim.

Code: [m1_count_controls.py](../../src/m1_count_controls.py). Checks: [test_m1_count_controls.py](../../tests/test_m1_count_controls.py). Exact source hashes, finite check registration and failures are bound in [JSON receipt](M1_COUNT_CONTROLS_20261001_v001.json). All scientific menu selection/execution remains root's future frozen-card work.

## Exact objective and information parity

For each patient, the fitting H&E scaler uses spatial mass normalized within that patient: `center=mean_p sum_i m_pi x_pi`, `variance=mean_p sum_i m_pi (x_pi-center)^2`; scales below `1e-8` become one. Counts/library never determine this scaler, hierarchy or spatial mass. The shared candidate `build_hierarchy` supplies the same geometry splits, root `[1,mean(x),mean(x^2)]` and per-depth node context `[1,mean_parent(x),mean_left(x)-mean_right(x),abs(diff),r,node_mass,depth]`.

For node j, `H_j(i)=(1-r_j)h_j` on its left descendants, `-r_j h_j` on its right descendants, zero elsewhere. Contexts at the same depth share coefficients, matching candidate capacity. The logit field is `z_i=h_root beta_root + sum_j H_j(i) beta_depth(j)` and `p_i=epsilon+(1-2epsilon)*sigmoid(z_i)`, epsilon=`1e-8`. The detail columns have spatial-mass-zero mean; logistic decoding does not preserve the candidate's probability-space mass conservation.

Count controls minimize the patient-equal average of

`-sum_i [C_i log(p_i)+(L_i-C_i)log(1-p_i)]/sum_i L_i + mean_q [A_q(p-C/L)]^2`,

plus `1e-6*||beta_root||^2 + lambda*sum_depth(depth+1)||beta_depth||^2`. Report weight is exactly one. Every count/trial pair is finite integer-valued with `L>=1` and `0<=C<=L`. The composite objective makes no independent-coordinate, capture, biological-state or calibration guarantee.

| Family | Mechanism/capacity |
|---|---|
| `tree_logit` | Same hierarchy/root/per-depth contexts as candidate, ordinary logit-Haar decoding. `K=1+2d+D(3d+4)`. |
| `gaussian_tree` | Exactly the same feature matrix, sigmoid, scaler, capacity and ridge; native loss replaces NLL with fixed working `0.5*sum_i L_i(p_i-C_i/L_i)^2/sum_i L_i`. This is a weighted fraction-loss comparator, with no learned variance or coverage claim. |
| `flexible_context` | Same tree columns plus local `x`, `x^2`, `sin(7*x_1)`, `cos(7*x_2)` and their interactions with global first/second moments. Adds `(2d+2)(1+2d)` coefficients; for d=1 the second trig coordinate uses the first. Larger capacity is explicitly charged. |
| `morphology` | Same global root context plus local x, all upper-triangle quadratic products, and local x times global means. Count/report objective; nonroot coefficients receive lambda. `K=1+2d+d+d(d+1)/2+d^2`. |
| `direct_report` | Legal global image moments, operator-aggregated local quadratic image/centered-coordinate descriptors and their global interactions. Patient-equal/operator-equal MSE ridge against supplied `A(C/L)`, with root stabilization `1e-6`. Its direct query head need not form a coherent common native field and is used only as a comparator. |

The tree/Gaussian/flexible depth and lambda menus, morphology lambda and direct MSE lambda menus are frozen by root. This code neither tunes them nor refits on tuning patients. Different native loss scales and direct-query capacity remain visible. A broad Gaussian law, kernel/reference control, published-method reproduction or efficacy claim is outside this implementation.

## APIs and computational validation

`fit_control(examples, family=..., max_depth=..., penalty=..., maxiter=..., card_id=...)` accepts the four native-field families. `predict_control(model,features,geometry,mass)` returns the common native probability field. `fit_direct(examples,penalty=...,card_id=...)` and `predict_direct(model,features,geometry,mass,operators)` implement the analytic ridge query head. All prediction APIs omit counts and target L. A missing `card_id` raises an error; the string is an audit hook, while root verifies the actual frozen card/roles/hash/resource limits.

Five constructed checks passed under existing Python312/scipy1.16.3: independent recursive path logits versus matrix columns with mass-zero and permutation checks; analytic gradients versus central differences for all four native families including report terms; equal-patient spatial scaler and no-RNA prediction signatures; direct normal-equation ridge versus augmented weighted least squares; one preregistered constant optimizer fixture. No artificial efficacy selection was performed.

The optimizer fixture was fixed before execution: eight sites, zero 2D features, integer C=2/L=40, unit spatial mass, one uniform-mean operator, tree_logit depth2/lambda.01/maxiter80. Its predicted fractions satisfy max deviation from .05 <.001. It tests that one bounded optimization/interface works, not general convergence, biological performance or a benefit over another arm. Count gradients are separately checked at arbitrary finite parameters without optimizer calls.

Successful batch: five checks, one optimizer invocation, internal wall1.5051469s/CPU.15625s, peak memory unmeasured. The earlier bundled-runtime import failed because SciPy was absent: no optimizer ran. Its original receipt mistakenly hardcoded optimizer1; `check_runtime_correction_v001.json` explicitly corrects actual count to zero and preserves the failure. No software was installed. Source changes between registrations added root's Gaussian control and canonical `src` imports; the final successful registration binds final source bytes.

Checks establish the stated computational behavior only. The root's independent known-law generator/card supplies supportive, null and adverse measurements and all fair comparisons. Real molecular measurement/region/support evidence, efficacy, calibration and untouched confirmation remain separate. Ncal0/qInfinity and all old negative cards remain unchanged.
