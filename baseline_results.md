# Baseline results

Model: google/gemma-4-e4b-it (bf16, Kaggle 2x T4)
Date: 2026-11-26

| Bug | Attempts | Result |
| --- | --- | --- |
| bug_01_off_by_one | 1 | pass |
| bug_02_wrong_comparison | 1 | pass |
| bug_03_mutable_default | 1 | pass |
| bug_04_missing_key | 1 | pass |
| bug_05_wrong_sort | 1 | pass |

Pass rate: 5/5

## Run 2 — 26 Nov 2026, 10 bugs (5 easy + 5 harder)

| Bug | Attempts | Result |
| --- | --- | --- |
| bug_01_off_by_one | 3 | fail |
| bug_02_wrong_comparison | 1 | pass |
| bug_03_mutable_default | 3 | fail |
| bug_04_missing_key | 3 | fail |
| bug_05_wrong_sort | 3 | fail |
| bug_06_type_error | 3 | fail |
| bug_07_missing_import | 3 | fail |
| bug_08_shared_state | 3 | fail |
| bug_09_slice_off_by_one | 3 | fail |
| bug_10_mutates_input | 3 | fail |

Pass rate: 1/10

Note: bugs 01, 03, 04, 05 passed in run 1 and failed in run 2 with the same
notebook settings (temperature 0.2, sampling on). The two notebooks were
diffed: identical prompt, loop and generation settings, only the 5 new bugs
added. So the swing is sampling variance, not the bugs. Next: greedy
decoding for a stable baseline, plus sampling several fixes per attempt and
keeping the one that passes (self-consistency).

## Run 3 — 28 Nov 2026, QAT 4-bit E4B on L4 x4 (PARTIAL — session died mid-run)

Model: google/gemma-4-e4b-it-qat-w4a16-ct, device_map={"": 0},
notebook notebook7a96633b13. Load verified clean: quantization compressed
(343/343), `has _hf_hook: False` (no AttributeError — the single-device-map
fix held), model on cuda:0, GPU 0 allocated 10.2 GB. Generate smoke test
passed. Install cell took 800 s. Session closed ~15:05 IST after ~56 min
in the real-bugs cell; `baseline_results.md` was never written on Kaggle.
Verified 30 Nov 18:28 IST: notebook session off, /kaggle/working empty.

### Dev bugs — 10/10, all PASS after 1 attempt

| Bug | Attempts | Result |
| --- | --- | --- |
| bug_01_off_by_one | 1 | pass |
| bug_02_wrong_comparison | 1 | pass |
| bug_03_mutable_default | 1 | pass |
| bug_04_missing_key | 1 | pass |
| bug_05_wrong_sort | 1 | pass |
| bug_06_type_error | 1 | pass |
| bug_07_missing_import | 1 | pass |
| bug_08_shared_state | 1 | pass |
| bug_09_slice_off_by_one | 1 | pass |
| bug_10_mutates_input | 1 | pass |

### Real bugs — PARTIAL, 2/6 completed

| Bug | Attempts | Result |
| --- | --- | --- |
| real_01_requests_content_type | 1 | pass |
| real_02_requests_super_len | 3 | fail |
| real_03_requests_netrc_auth | 3 | fail |
| real_04_httpx_primitive_value | 1 | pass |
| real_05_httpx_text_chunker | 3 | fail |
| real_06_httpx_no_proxy | 3 | fail |
| real_07_httpx_urlencode_space | — | started, no result |
| real_08_httpx_ipv4_regex | — | not reached |
| real_09_httpx_gen_delims | — | not reached |
| real_10_rich_escape | — | not reached |
| real_11_rich_markup_parse | — | not reached |

Note: the base QAT model is strong on synthetic bugs (10/10, first attempt)
but weak on real ones so far (2/6). This partial number is the bar LoRA
training has to beat — a fresh run is needed to complete real_07–11.
