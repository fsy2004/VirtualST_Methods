# Focused optimizer counter correction

2026-10-17 / coordinated root source-intake followup. The original v002 source
completion `aa80bcaa...` and all51 version-qualified checks remain unchanged.

In `transactions.bp_step`, optimizer_step_attempts remains immediately before
optimizer.step(). Executed_bp_updates and its diagnostics flag now advance only
after that call returns successfully, alongside optimizer_steps; committed count
still requires all later objective/fence/export/publication checks to pass.
An exception consumes the attempt/work opportunity but is not a returned update.
Successful numerical paths, caps, metric, schemas and checker source are unchanged.

One new regression supplies a handwritten existing AdamW state and injects a
raising step that changes a selected tensor, moment/counter and learning rate.
It asserts attempt1/executed0/committed0 and exact parameter/optimizer restoration.
There is no warmup optimizer step or scientific fit.

Retained checks under counter_fix_v003/: run001 reproduces the old executed1
failure,1test/16.140s including imports; run002 passes1test/15.031s. Both retain
their exact source snapshots and logs. The original51 checks were not rerun.
Only transactions.py and test_transactions.py supersede their earlier CURRENT
pins; all original copies/receipts remain historical evidence. Completion revision
`completion_counter_fix_v003.json` pins the final current source/test tree.

No actual payload/model/CUDA/server/release/canonical/Git action occurred. All
writers/helpers/processes stop after the new receipt; root resumes its held
independent literal roundtrip and prospective actual freeze.
