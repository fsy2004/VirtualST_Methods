# Independent actual-result recheck

Status: PASS. No fit, test, source edit or original-result modification.

Exact configuration: `547f344c1841703f799e690fbf0781753b9e97c0301e9d504a2359eed9657c2f`.

Verified 23 input byte pins before count/selection decoding, 34 executed snapshot files, 107 sealed artifact files (six models/48 fields), E1/F1/G2/H1 post-seal read order, and 304/67/189 occupied/fit/evaluation tiles.

Raw gzip CSV parsing converted only the exact six gene columns across B-D/E-H, joined literal IDs to exact original integer selection coordinates, and independently used every internal cardinal directed edge of the original 4x4 origin0 tile with its unchanged denominator. A1 RNA was never opened. Eight feature caches were byte-hashed only.

| Arm | Source-equal primary MSE | Offset MSE | Centered MSE |
|---|---:|---:|---:|
|mean_product|34.4032479658|23.182796068|11.2204518978|
|training_query_constant|22.3709914839|22.303563822|0.0674276619063|
|calibration_ridge|114.611427675|76.2180702775|38.3933573975|
|additive_image_ridge|162.086541477|116.07071258|46.0158288967|
|directed_pair_outer_ridge|239.599546909|159.381611384|80.2179355247|

| Source | A2 observed mean | B4 observed mean | Query mean | Query population variance | Nonzero queries / eligible |
|---|---:|---:|---:|---:|---:|
|B1|2.59661017|0.938983051|9.48529966|782.680138|16/27|
|C1|0.784090909|0.926136364|2.0449359|32.6185388|10/15|
|D1|2.44444444|1.16013072|3.03304367|8.09561292|23/25|
|E1|0.407155026|0.29471891|0.129661195|0.0506640551|27/48|
|F1|0.439942113|0.520984081|0.306277109|0.154891665|48/53|
|G2|0.0428265525|0.0942184154|0.00614375462|0.00104404293|3/41|
|H1|0.0897226754|0.564437194|0.0900437415|0.0631108847|17/47|

Fitted constant 4.85442640934471 equals the independently computed source-equal B-D query mean 4.85442640934471.

Maximum absolute saved-versus-recomputed metric discrepancy: 1.7053e-13.

Self-inclusive output accounting: 1,518,793 bytes, including 219,830 result bytes. Actual instrumented snapshot: 22.93805820000125 s, sampled max RSS 450510848 bytes; 7 fits/10 components/100 accepted Armijo updates. Runtime snapshots exclude interpreter startup and precede final JSON commit; encoder cost is separate.

Wrapper exit code 1 occurred at the archived CLI summary print after the runner saved the scientific result. Its outer wall time was 23.8902921 s. The invocation and stdout/stderr byte pins are retained in the JSON.

The specified finite pair-outer candidate loses the prespecified primary contrast versus calibration and has no additive-image increment on the source-equal MSE; expansion of this fixed candidate stops under the protocol.

The finite common head stopped at100steps with gradient0.07282690917347726; these results do not certify a stationary or correct conditional mean.

All four evaluation sources are adaptive; source identity is not verified independent-patient identity.

The seven-file six-gene diagnostics describe observed program/query magnitude and sparsity only. They establish no global-capture/QC or biological mechanism.

No conditional-covariance recovery, coherent-law comparison, physical contact, arbitrary resolution, or general H-information impossibility follows.

The saved numerical result is complete. The separately reported CLI summary serialization error occurs after save and is distinct from scientific execution status; this independent check does not rerun or repair it.

Runtime/RSS values are inherited instrumented snapshots, not a fresh timing measurement or measured program-termination timestamp; inherited encoder cost is separate.


Complete raw and primary per-source decompositions, direct tile values/denominators, program nonzero diagnostics, and all exact read/input/output/source hashes are in the adjacent JSON.
