# C14-C7 closeout provenance clarification

2026-09-26 Asia/Shanghai. The frozen worker MD is chronological and preserves intermediate checkpoint prose. Its statements that calibration/evaluation or numerical feasibility were still unopened/unknown describe those earlier stages; final current status is the independently replayed closed negative result in C14_C7_HUB_CLOSEOUT_v001.md/json.

The worker MD's historical attempt001 ledger digest contains a transcription error: the 65-character text has an extra `a` in `494daaa977`. The actual 64-character hash observed at root's literal acceptance and stored in C14_C7_TABLE_RELEASE_v001.json is `3375207b7f01e77987511e1b494daa977b20e0840c9f06e6ed2b5a7e980edca8`. This clarification preserves the worker's frozen bytes; it does not reconstruct or overwrite a historical ledger. The final seven-attempt ledger is separately bound at `10a1f53511c078e42c930b82d7388cb4b193fa75e03bc35c95dccdef8c070750`.
