# Loadings: preserve the new field rather than import an incompatible constraint

2026-10-17 / D203 follow-up. Root independently read original
https://arxiv.org/html/2012.02155v2 , sections2.3/3 equations4-7 and section3.1.
This adds primary-source depth to the frozen V006 synthesis without changing it.
The source's stationary gene loadings use a sum-to-zero constraint; that constraint
is not automatically a harmless gauge for the new H-varying native-support field.

For our contrast b_ijgh=Kij(u_ig dot u_jh-u_ih dot u_jg), orthogonal rotations or
channel permutations of ALL loadings preserve b. Fixed row/gene additions to a
also cancel from D a. These are valid invariances. Common additions to u generally
change b. Thus the current unconstrained u network is retained; its coordinates
remain nonidentifiable and receive no biological meaning.

An exact native-graph counterexample makes the boundary concrete. Use a three-node
path with its closed-neighborhood kernel: K12=K23=sqrt(2/3), K31=1/2. For two genes
and one latent channel, let u_g=(1,0,-1), u_h=(0,0,0); all b are0. Add the SAME1 to
every loading. Then b12=b23=sqrt(2/3), b31=-1, with cycle2sqrt(2/3)-1>0. A mean
potential has zero cycle, so no change of a absorbs this shift on all three pairs.
Enforcing gene-centered loadings for TWO genes makes u_ih=-u_ig everywhere;
symmetry of the dot product then makes b identically0, removing the very extra
arrangement term. This is a representation restriction, not mere identification.

Likewise, H variation alone is insufficient: scalar location modulation
u_ig=s_i*v_g still gives b=0. The proposed network permits the necessary
gene-specific changes across locations; it does not guarantee a useful one.
This sharpens the mechanism control without adding a module, hyperparameter,
scientific claim or source alteration. Core14 source pins stay unchanged.

work/research_hub_20261016/arrangement_loading_gauge_check_v001.json records the
finite arithmetic check (cycle0.6329931618554521); zero actual payload reads/fits.
The algebra supplies the general identities; no real molecular result follows.
