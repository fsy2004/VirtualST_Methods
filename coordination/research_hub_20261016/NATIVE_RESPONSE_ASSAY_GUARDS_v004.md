# D298 / Complete owned-read guards without duplicate inner checks

V004300s B-only qualifier CLOSED at300.000s/supervisor300.594s/RSS450580480B.
Both native count and scaled-mean scans completed13181718canonical entries each;
selected panel creation entered279.828s and timed out20.172s later. No fit/C/held
truth. Full source/raw output and UNKNOWN in-flight work remain; no retry/extension.

Extend v003 guard contract only at an internal ownership boundary. Helpers
read_verified_member and DirectoryAssay._member_read default _outer_guarded=False,
retaining their entry/end guards. DirectoryAssay.read and PanelCache.read already
validate before data/mask and before returning their owned pair; only these owned
wrappers passTrue to avoid duplicating the same snapshot traversal on each member.
Counts/mask temporary arrays remain internal until domain and final live checks
succeed. Physical leaf miss checks/hashes, standalone numeric-domain helper checks,
uncached strict reads, pass/commit full hashes and active-yield guards are unchanged.

A fully warm complete read has exactly2outer snapshot checks and no physicalmiss.
Persisting snapshot-detectable mutation on an immutable cached hit must reject the
complete read before assay_read_returns increments. Reuse the v003 mutation tests,
native exact-stat/missing/order and full C/held public pipeline checks. ROOT-only
execution after source-writerALLSTOP; math-only positive-operation work is disjoint.
New source/protocol/output after these checks, SAME300s/3.5GiB resource qualification.
This remains implementation cost repair; D297 positive algorithm construction is
the scientific subject. No server/credentials/finalmainline selection.
