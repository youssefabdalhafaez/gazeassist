# Measured results and their sources

Every number is copied from a report file in the private repository (paths relative to that
repository). Tags: **[OFFLINE]** = photos run through the pipeline, **[SYNTHETIC]** = a generated
camera feed with a drawn face and objects, **[PUBLIC DATASET]** = a public benchmark used as a proxy.
**No number here was measured with a real person using the app.**

## Object recognition (threshold 0.40) [OFFLINE]

Source: `reports/phase0/recognition_summary.json` (492 rows; Wikimedia Commons photos, not
republished here).

| Test set | Photos | Correct announcements | Wrong announcements | Precision | Recall |
|---|---|---|---|---|---|
| In-vocabulary, clean | 102 | 79 | 5 | 94.0 % | 77.5 % |
| In-vocabulary, downscaled to ~110 px | 102 | 51 | 5 | 91.1 % | 50.0 % |
| In-vocabulary, downscaled to ~70 px | 102 | 24 | 6 | 80.0 % | 23.5 % |

## Weakness 1: objects outside the vocabulary [OFFLINE]

Source: `reports/phase0/recognition_summary.json`, `docs/PHASE_0_MASTER_REPORT.md` (exit table: **FAIL**).

| Test set | Photos | Wrongly given a known name | Correctly silent |
|---|---|---|---|
| Not in vocabulary, clean | 62 | **39 (62.9 %)** | 22 |
| Not in vocabulary, ~110 px | 62 | 21 (33.9 %) | 20 |
| Not in vocabulary, ~70 px | 62 | 21 (33.9 %) | 15 |

In the smaller sets many objects were not detected at all (21 and 26 of 62), which is why the
false-acceptance rate looks lower there.

## Weakness 2: no measurement with real users

Gaze-to-object accuracy, calibration quality, distance accuracy and natural-use behaviour are
**BLOCKED / not measured**: they need a live session with a person. Only two synthetic offscreen UI
checks exist in the validation folder. Source: `docs/PHASE_0_MASTER_REPORT.md` section 16.

## Performance [SYNTHETIC]

Source: `reports/phase0/performance.json`, `reports/phase0/soak_summary.json`. Machine: 8 GB RAM
Windows laptop, GTX 1650, on AC power.

| Metric | Value |
|---|---|
| Mean processing rate | 11.5 fps (median 11.9) |
| Start-up (model loading) | 8.8 s |
| Isolated model latency, median | face 18 ms, gaze 28 ms, detector 33 ms (67 ms with foveal pass), CLIP 15.5 ms, depth 45 ms |
| Memory | about 2.1 GB RAM, 949 MB GPU |
| 30-minute soak | completed, 0 errors, no crash, GPU memory constant |

## Depth ratio [PUBLIC DATASET]

Source: `reports/depth_model_evaluation.json` (Middlebury stereo, 15 scenes, 8,962 point pairs).
Median absolute error of the object/eye depth ratio: 7.5 %; 90th percentile 25.6 %. This is a proxy,
not a measurement of the app's distance label in a real room.

## Automated tests

135 pytest tests passed (unit, threaded engine integration, simulated 3D geometry). Run on
2026-11-30 after restoring the environment.
