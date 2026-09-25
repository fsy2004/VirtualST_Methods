# C12 first-context common-preparation diagnosis

One cProfile pass reused the saved SUPPORTIVE 62001/m16/c00 native array. No new world or context was generated. This is diagnostic timing; cProfile overhead prevents using it as an efficacy result.

- Native object: 0.001734700010274537 wall s; compiler: 0.09160139999585226 wall s; greedy: 0.9070059999939986 wall s.
- One-second clock: deadline; compiled=True; greedy complete=False; transitions=104137.
- Profiled common elapsed: 1.000442 wall s, 0.093750 CPU s.

## Largest cumulative Python-profile entries

- `c12_report_planner.py:518 joint_greedy`: 0.906896 cumulative profile s; 1 calls.
- `c12_report_planner.py:236 _conflict`: 0.203146 cumulative profile s; 213432 calls.
- `c12_report_planner.py:565 <genexpr>`: 0.165483 cumulative profile s; 98172 calls.
- `c12_report_planner.py:370 _as_state`: 0.114710 cumulative profile s; 3119 calls.
- `c12_report_planner.py:106 mask_mass`: 0.106157 cumulative profile s; 103600 calls.
- `c12_report_planner.py:323 expired`: 0.105477 cumulative profile s; 104797 calls.
- `~:0 <method 'startswith' of 'str' objects>`: 0.101472 cumulative profile s; 426462 calls.
- `c12_report_planner.py:157 compile_problem`: 0.091575 cumulative profile s; 1 calls.

The frozen first-context efficacy record remains unchanged. See the JSON for all timings, source/input hashes and the complete top-30 profile list.

## Resource charge

The diagnostic command used 0.156250 whole-process CPU seconds and 2.138981 external wall seconds, within its 5/15-second limits. Conservatively including original-context startup, the combined science charge is at most 4.274670 CPU seconds and 15.420094 external wall seconds.
