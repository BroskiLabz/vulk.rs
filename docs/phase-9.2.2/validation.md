# T4 prefill validation for PR #11

**Merge and T4 rollout remain on hold.** The [integrated T4 run](integrated-t4.md)
passed 35 of 35 release checks on 0.5B and 24 of 32 on 3B. The
[full table](integrated-gates.csv) includes all eight misses. The
driver denied the clock lock. The same-source first-text results
are observations under host-controlled clocks.

The T4 build selects prefill alone when `VULK_T4_EXPERIMENT` is
unset. Decode and the two MLP overrides remain opt-in. The
[release criteria](../phase-9.2.2.md) and [review hold](https://github.com/BroskiLabz/vulk.rs/pull/11#issuecomment-8256813968)
remain in effect. The earlier runs below predate integration with
`c7429c3`.

## Which comparison answers which question?

- To measure the effect of prefill, compare `baseline` with the unset
  build on the same source and GPU. Both use FP16 weights and KV.
- To assess release readiness, compare the unset build with Phase 9.2
  (`219a0ef`), llama.cpp b13701 and the fixed absolute targets. Apply
  the thresholds to each model, workload and order as specified in
  [recovery.py](../../tools/bench/recovery.py).
- The [five-build study](t4-prefill.md) predates the default change.
  Its 24 paired comparisons used one 3B client. The [original Phase
  9.2.2 tables](../phase-9.2.2.md#main-run) used all three changes.

## Earlier two-model run

The [two-model validation](https://github.com/BroskiLabz/vulk.rs/pull/11#issuecomment-8277679549)
used `994e04f` with the validation patch later committed as `a16fb1a`.
The tested tree was
`58783bca2af51e89d4a4352fd21b933cf9c2110a63636b5c46ed8f50bee56d2e`.
The same-source comparison used eight pairs per workload. First text
ends at the first nonempty event. Stream rate covers the next 31
intervals. Times are medians in milliseconds.

| Model | Input | Baseline first | Unset first | Baseline tokens/s | Unset tokens/s |
|---|---:|---:|---:|---:|---:|
| 0.5B | 2,048 | 399.8 | 331.0 | 145.25 | 145.54 |
| 0.5B | 3,968 | 1,241.5 | 981.3 | 128.01 | 128.08 |
| 3B | 2,048 | 1,539.3 | 1,400.4 | 23.97 | 23.01 |
| 3B | 3,968 | 4,297.1 | 3,723.6 | 24.25 | 23.09 |

The separate release comparison passed 59 of 67 gates. All eight
misses were on 3B. Each build completed 128 of 128 pressure requests
at full length. Trusted reuse skipped 240 of 256 and 256 of 257 input
tokens. Controls skipped zero. All 96 same-schedule ID digests matched.
The 0.5B cold and cached schedules still diverged at 4,093 inputs on
both builds. [Issue #14](https://github.com/BroskiLabz/vulk.rs/issues/14)
tracks that difference.

## Conditioned 3B repeat on January 1, 2027

This separate run used `a16fb1a` with private terminal ID capture on
both Vulk servers. Each invocation ran at least 35 seconds of conditioning
before the normal warmups. Both were excluded from scored requests.
The paired comparison used four prompt cohorts in both orders on one
Tesla T4. The driver rejected the clock lock. All observations count.

| Input | Baseline first ms | Unset first ms | Baseline tokens/s | Unset tokens/s |
|---|---:|---:|---:|---:|
| 2,048 | 1,512.80 | 1,355.51 | 29.88 | 29.69 |
| 3,968 | 4,215.21 | 3,602.82 | 29.05 | 29.08 |

The same-source medians imply 10.4% and 14.5% less time to first text.
Only 12 of 24 paired 2,048-input observations and two of 24 at 3,968
matched on clocks and temperature. The latter two had the same order.
Matching required median SM clocks within 5% of the lower value, equal
median memory clocks and median temperatures within 5 degrees Celsius.
This run cannot isolate a causal clock effect.

### Release comparison on the same card

The separate three-server run passed 26 of 32 gates. The following
table lists all six misses. A ratio above one favors Vulk.

| Workload | Metric | Observed | Requirement |
|---|---|---:|---:|
| 2,048 to 32 | First text, ms | 1,357.05 | At most 1,344.89 |
| 2,048 to 32 | Stream tokens/s | 29.76 | At least 34 |
| 3,968 to 32 | First text, ms | 3,605.23 | At most 3,499.50 |
| 3,968 to 32 | Stream tokens/s | 29.05 | At least 32 |
| 8 clients, 128 to 64 | Throughput vs llama.cpp | 0.999728 | Above 1 |
| Same, llama.cpp first | Throughput vs llama.cpp | 0.997645 | Above 1 |

At 32 clients with 128 inputs and 64 outputs, Vulk delivered 1.0843
times the throughput of llama.cpp. The p95 inter-token gap was 105.54 ms
for Vulk and 55.47 ms for llama.cpp. Check both measures before choosing
an admission policy.

Matched single-client, context, synthetic multi-client and mixed Vulk
outputs agreed on raw token IDs. Eight-client prose differed on 16 of
192 matched responses in the same-source run and 22 of 192 in the
release run. Repeating the same cohorts on each binary also changed
7 of 96 and 11 of 96 responses respectively. The cause remains open.
The private runner captured Vulk IDs at completion and compared them
after timing. llama.cpp supplied a timing reference.

### SHA-256 records for the 3B repeat

| Artifact | SHA-256 |
|---|---|
| Private measurement patch | `db7d09cbbc638be19e19ae9d554477b2dcaa2bf357515ec69d6955104033ffb4` |
| Phase 9.2 ID capture patch | `e56263eee95d6e0e145c64a05c5c8efc67176e679611625fcc936ff86643a5c6` |
| Same-source targets | `040df22251c40099587b0f42689dca65923a867366708d367e6e7f622984bc84` |
| Release targets | `1342fd7e6413dd14b930f103e9b233365951fe9f35536fa4153bb8b472e8363a` |
| Release gates | `b32dfe5028b2303a4b5ff0f98893b773b87f269d3e7b1b22a2416778d79634cf` |
| Release comparisons | `7a4d057b3050392fadc25a2fccd24f490eb2251c0e83047939da141d2351561e` |
