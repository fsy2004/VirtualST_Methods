# V046 independent whole-operation challenge

Status: SOURCE_THEORY_ONLY; blind ancestry challenge derived before reading the new construction. No candidate selected, source implementation changed, numerical operation performed or utility judged. Frozen RRR/model4898/kernel8a9 remain unassessed scientifically. Resource failure supplied by root is computational incompleteness.

## Operative strongest baseline

Fresh source reads establish R5 -> R4 -> R3 -> S. R5/R4 change bounded fitting and qualification, while `predict` delegates S. R3 supplies the composite hard-profile derivative. S uses seeded32-coordinate projected patch embeddings, fitting-only common scaler, eight D4 correspondence costs, source graph-smoothed signed count fields, and native absolute anchors. In strongest LOCALG mode, local coordinates disable relation_mix/alpha/rho; P40=P0 and the joint-local difference is zero, hence gamma=0. It retains learned appearance weights, null mass/temperature, and graph smoothing kappa. It is not an unlearned mean-neighbour comparator.

For donor s, gene g, S stores approximately v_sg=C_sg(M_sg+kappa*L_s+eta*I)^-1 M_sg C_sg y_sg, with observed-entry centering, and a pooled patient-balanced native anchor b_g. Query LOCALG is clip0[b_g+mean_(supported s)(n_query P0(q,s) v_sg)]. P0 is a row-scaled softmax with a null atom, not a row-stochastic average of raw counts. Signed, centered fields permit predictions outside the raw source count convex hull. It uses H shared across all genes and learns shared metric parameters against all-gene native risk; this is shared representation, not an explicit learned low-rank output operator.

S learns its H scaler on both fitting donors, including each pseudoquery donor's H, while keeping that donor's RNA out of the reference field. The newer source1 inner selector uses training-donor-only H preprocessing. These are lawful but different learning protocols; outer information matching does not mean identical inner preprocessing. Exact immutable R5LOCALG must remain a comparator.

Native weights were freshly traced to `d407_joint_native_v043e.native`: w_pig=m_pig/(P*N_p), N_p=sum_ig m_pig. Native observed zeros remain entries. Held risk is observed SSE/N_held; no extra /256 or gene-standardization. Fitting regularizers are not scientific scoring penalties.

## What two-source calibration can establish

For one training donor, FE and pooled centering have the same means/operators/anchors. Thus C/P rank paths and G/C0 ridge paths coincide, including selected labels under identical arithmetic. Source LODO may discriminate rank restrictions versus a full response by predicting the other donor, but it cannot identify a benefit of FE over pooled fitting. Final train-two fitting is the first point where FE and pooled operations differ. Equal labels/opportunity counts do not make their effective flexibility equal.

Within an exact mask group, M=L^-1 T and B_r=L^-T M_r solve the declared rank-constrained ridge objective, with J*=J0-sum_retained sigma^2. A full selected group reproduces its G0 slope and anchor. Mask groups may jointly yield rank above the common nominal label; singleton groups contain no cross-gene sharing. Shared squared-error regression estimates a conditional observed-count mean. Two laws with the same mean but different conditional gene covariance have the same squared-error Bayes predictor; this loss alone cannot identify latent biological coexpression or distinguish a low-rank assay effect from biology.

## New blind counterexample: donor-offset-resistant fitting is not offset-resistant selection

Consider an always-observed scalar tissue coordinate x and a gene with y=b+x+a_p. Let source donor1 have x=-1,+1 and a1=0; donor2 x=1,3 and a2=-2. Choose integer b>=3 so all native counts are nonnegative integers. Repeat each level equally to obtain36 spots. Both donors' observed mean counts are b, despite a genuine common within-donor slope1.

An inner fitted slope t predicts the other donor using its training anchor: yhat=b+t*(x-m_source), where source x means are0 and2. Each directed held risk is

R_inner(t)=(t-1)^2+4*t^2.

The rank0 risk is1. Any full-ridge retained slope t>2/5 has risk>1, so source LODO chooses rank0 over that full response. This witness is symbolic and conditional on that slope range, not a computation of the frozen Gaussian kernel. It can be embedded in a common always-observed response group; identical genes do not become extra donors.

After final two-donor FE fitting, let the nonzero full slope be q in(0,1]. Its composition-adjusted anchor is b-q. For a new donor with x=1,3 but invisible offset a*=0, the full model has risk

R_new(q)=(q-2)^2+(q-1)^2 <5=R_new(0).

At q=1 these risks are1 and5. The two inner folds agreed and still selected the worse new-donor operation. More generally, for a fitted slope error delta, held error contains delta*(m_held-m_source)+(a_source-a_held); its square appears in absolute-risk selection. Centering cancels additive offsets in training slopes, while rank choice can still respond to their interaction with composition shift.

Usable repair within current information is a bounded claim and transparent operation: preserve absolute native-risk selection and its once-only outer endpoint; retain fixed full G0 and pooled controls; record per-donor/gene risk as within-residual variance plus squared residual mean, without using it to retune. A contrast-only selector would delete the very absolute information needed by the endpoint. Learning an unseen offset from two donor marginals is not an identified repair. A robust offset-radius objective would require a new explicit assumption/estimator and separate construction, never a silent score-dependent switch.

## New arrangement kernel: independent proof against the first frozen draft

Initial new memo read once at SHA f4b296c6375daebd87a95d162be5796d14d606eceec65460b1c05e0bdccec046. The complete author STOP snapshot fb0154089cd107cd4a6e1083f91e5a81ec9c63d7f58dcf4523dae6da0d944067 and companion JSON were then read completely. Root removed the obsolete edge-pair recomputation sentence; that delta was freshly read and final live hashes verified: MD6d25b6506293dac469f8eacd8a174061454a96747805525250b33a7fa454137c / JSON5d31894f5ed433fb236509a98bb41154a4dbf42bc16a78b143cb5f730b06054a.

Let phi be the Gaussian patch feature and s(x,y)=[phi(x) tensor phi(y)+phi(y) tensor phi(x)]/2. Its inner product is [k(x,u)k(y,v)+k(x,v)k(y,u)]/2, exactly the proposed symmetric edge kernel. Nonnegative normalized edge averages, the zero-support indicator outer product, kernel sums and the context product preserve PSD. Numerical PSD tolerance/cutoff remains a separate finite arithmetic policy.

Strict positive witness: on a uniform2x2 grid compare compact rows AA/BB with checker rows AB/BA and identical context. Their unordered patch measures coincide. Compact edge embedding minus checker embedding is (phi(A)-phi(B)) tensor (phi(A)-phi(B))/4. For r=k(A,B)<1 its squared norm is (1-r)^2/4>0. The mixture Knew=(KL+KE)*KC/2 therefore gives positive squared feature distance (1-r)^2/8 while old KL*KC gives0. On the actual14x14 grid, a left/right7-column split versus checkerboard has edge counts(AA,BB,AB)=(175,175,14) versus(0,0,364); the embedding difference is175/364 times the same tensor square. This proves representation separation, not a molecular effect or empirical gain.

Negative witness: fixed composition and uniform weights with identical unordered adjacent-pair histograms produce the same KL, KE and context product even for layouts outside one D4 orbit. Existence follows because balanced binary14x14 layouts number binomial(196,98), vastly exceeding8*(365^2), an upper bound on D4-orbit size times possible edge histograms. Thus spatial organization is only partly observed by this embedding. A physical image rotation can change encoder values: D4 invariance holds for relabeling patch vectors and weights along a grid automorphism, not automatically for rotating the original image.

## Exact computational factorization, independently verified

For a spot pair compute P_ab=k(x_ia,x_jb) once. Let A_i be symmetric sparse adjacency with A_i[a,b]=q_i(edge)/2 on each directed occurrence, zero otherwise. Then

KE(i,j)=tr(A_i P A_j P^T)=inner_F(A_i P, P A_j).

Expanding four endpoint orientations gives exactly one half of the two proposed products for every unordered edge pair. No approximation, learned parameter or altered normalization occurs. Evaluate A_i P and P A_j through sparse edge accumulation, followed by a Frobenius dot. Cost is O(196^2*768+196*(E_i+E_j)+196^2), memory O(196^2+E_i+E_j) with a constant number of patch-sized matrices. KL=w_i^T P w_j reuses P. Add the zero-edge-mass indicator separately. Neither four fresh Gaussian distance calls per edge pair nor a dense196^3 multiply is necessary. This corrects the draft's cost argument, not frozen model bytes, and provides no actual resource-admission guarantee.

## Concrete completion requirements

The construction has a lawful representation gain witness. Before implementation, specify a single frozen edge topology and metadata proof, weights/mass-zero behavior, exact sparse accumulation order, all fold-local scaling/bandwidths, mask-group fitting, saved query and complete resource accounting. Additional arrangement-removal arm must be explicitly named and receive its own full prospective identity, fit/query/publication and primary-comparator treatment if arrangement benefit is required. Replacing KE by KL reproduces the old product kernel only with identical preprocessing/weights/bandwidth/native penalty conventions. Changed kernel scale or regularization alone cannot establish spatial gain. Preserve all current scientific negatives and the unassessed frozen RRR separately.

Fresh reading: complete R5 operative fit/predict and optimizer source; complete R4 delegation/fit/predict source; targeted R3 coordinates/hard_profile/evaluate; S projection/scaler/pair costs, graph/count fields, training episodes/save/query/predict; native weighting primitive and runner mode mapping. Prior V045 whole_learning read in targeted early mechanism, fixed-effects repair, distribution-kernel, V2/operator/RKHS and final precedence sections; calibration T2-T4/final contract targeted, with earlier static-review knowledge reused. Large combined reads were truncated, so no complete historical ancestor/150-line memo audit is claimed. New V046 memo and JSON: complete initial and author STOP reads, followed by root final delta/hash verification as recorded above. No new primary literature accessed; cited papers in old memos were not independently reread. No model imports, arrays, scientific numerics, worker launch, graph writes or source edits.

## Final judgment on the frozen construction

No unresolved algebraic defect was found in the symmetrized PSD kernel, q/2 trace normalization, sparse Frobenius factorization, strict14x14 separation witness, or the inherited closed mask-group RRR operation when interpreted under the final calibration precedence. The final source now consistently reuses P; the earlier repeated-distance cost is superseded and removed.

The substantive open scientific joint is response transfer: an arrangement-sensitive representation does not establish that its new directions predict independent-donor native counts, and the source-two selector can prefer accidental offset/composition compensation. Its source-only repair is not identified. Actual grid-position metadata and finite execution/state contracts still require concrete verification before source implementation or resource admission; the exact factorization does not show that the host memory floor admits the actual H bank. A prospective spatial-removal identity/accounting and primary pool need to be frozen before an actual discriminator. These are explicit construction-to-execution prerequisites and empirical uncertainties, not a negative scientific outcome or a demand to change frozen model bytes.