# D285 / Independent root challenges for response-model optimization

Status: analytic/source deductions only; no fit, scientific data or efficacy
measurement. Accepted v002 and F-replay source remain unchanged. These checks
constrain the ongoing optimized construction, not the user's final mainline.

## Task-aligned coordinates

Let a two-gene native target be Y=(mu1+x,mu2+epsilon*z), with sufficiently large
positive mu1/mu2, centered uncorrelated x/z, Var(x)>epsilon^2 Var(z), and rank1.
Suppose an H-only warm direct model already predicts d=(mu1+x,mu2). Raw within-
patient variance axes select V=e1 in the exact covariance version. Then every
prediction ReLU(d+c_B V u(H)) has second coordinate mu2: even an oracle response
reader cannot remove epsilon^2 E[z^2] second-gene error. This is a restriction of
the fixed correction subspace, not absent H signal. The existing finite masked
axis iteration is not claimed to return exact PCA on arbitrary data; this ideal
case isolates the representational issue.

A residual-aligned e2 frame permits that correction if H contains z. An equally
informed residual-direct learner also permits it. Therefore a corrected frame
must be compared separately from the signed inverse operator: raw-frame versus
residual-frame versus task-updated frame, and inverse versus matched residual
direct/ECO. Frame improvement alone cannot establish an inverse benefit.
Overfit full-B direct residuals can collapse; the new construction must state its
warmup, ancestry, exclusion or regularization recipe and all extra fitting work.

## Artificial case-size dependence of unnormalized nuisance

In one observation channel with A=a*I, Omega=omega*I, N=1_n and constant r=r0*1_n,
the existing Q=Omega-Omega*N*(N' Omega N+gamma)^-1*N'*Omega has constant-mode
eigenvalue q_n=omega*gamma/(omega*n+gamma). Consequently

    z_i = a*q_n*r0/(a^2*q_n+lambda)

shrinks toward zero with n at fixed positive a/omega/gamma/lambda/r0. The image
pattern has not lost information; the declared nuisance ridge changed its
effective relation to sample count. With N=1_n/sqrt(n), that eigenvalue is instead
omega*gamma/(omega+gamma), independent of n. The actual full multi-channel/stain
system still needs its complete Gram and zero-column rules; the scalar example
does not assert independence of general heterogeneous context or arbitrary
resampling. This is a concrete normalization obligation for the new model.

## Initialization loss is not inverse usefulness

The v002 initializer jointly changes learned r, background, A, Omega and gamma in
(r-A*teacherZ)'Q(r-A*teacherZ), plus its declared operator penalty. In the scalar
nuisance example, dq_n/dgamma=omega^2*n/(omega*n+gamma)^2>0. Lower gamma can reduce
that score while leaving the response residual unchanged. Positive finite bounds
limit this direction but do not make a smaller initialization score a certificate
of better native inverse predictions. Likewise, flexible learned-r channels can
alter the initialization target. Freeze the target/precision/frame during any
operator-only initializer, then optimize the actual H-only native-risk estimator.
This repair removes a specific shortcut; it does not prove empirical improvement.

## Global reference energy requires a global derivative

For fixed positive reference precisions Qref_s and declared case weights w_s, let
nu^2=epsilon^2+sum_s w_s*trace(A_s'Qref_s A_s). If barG_s=dL/d(A_s/nu), then

    dL/dA_s = barG_s/nu
              - w_s*Qref_s*A_s * sum_t inner(barG_t,A_t)/nu^3.

The second term couples all B cases. A valid limited-memory implementation can
collect one shared nu-leaf adjoint from the casewise native losses and apply the
global reference-energy VJP once. Detaching nu inside every case omits it.
Export must bind the final B scalar to final parameters/ancestry, then hold it
fixed on new H; normalizing every new slide would remove some amplitude signal.
If Qref/weights/epsilon also depend on trained parameters, their derivatives are
additional and this fixed-reference expression is insufficient.

## Local feasibility and the next scientific boundary

The metadata-only feasibility receipt verifies that paired original JPEG/count/
selection files and the existing encoder/runtime are locally present, with an
8GiB GPU. File-size matches are not fresh content hashes; free resources are not
exclusive budgets; new training throughput/peak have not been measured. Server
necessity is therefore not established. After the optimized estimator, complete
learning/deployment and resource contract mature, freeze one bounded local real
discriminator if feasible. Preserve all adaptive patient/source/assay/pretraining
limitations, all full-context requirements and every earlier negative result.
