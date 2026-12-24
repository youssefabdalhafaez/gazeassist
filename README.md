# GazeAssist — look at an object, hear its name

> **Showcase repository.** This repository documents the project and contains a few small sample
> files. **The full source code is private.** © 2026 Youssef Abdelhafeaz Abdelraheem. **All rights reserved.**
> No licence is granted to use, copy, modify or distribute any part of this repository or of the
> private code base.

## The problem

Naming the object in front of you normally needs a phone or a voice assistant that you point,
tap or describe. GazeAssist explores a hands-free alternative that uses **one ordinary webcam**:
it sees your face and the objects in front of you, works out which object you are looking at,
and says its name aloud once. It also shows an approximate eye-to-object distance (display only,
never spoken).

It is an **experimental research prototype** for Windows. It is not a medical or certified
assistive device.

## What works today

| Feature | Status |
|---|---|
| One webcam: face, gaze direction and object detection in one pipeline | Working (tested with a synthetic camera and a live camera with no person in view) |
| Personal calibration on **physical objects** (not screen points), about 2 minutes | Implemented; unit and simulation tests pass |
| Open-vocabulary detection (~59 everyday objects) with identification by CLIP | Working; measured offline (see Results) |
| Stays silent when unsure (confidence threshold + margin guard) | Working |
| Says each object once; no repeat on re-detection; ignores objects worn on the body | Working |
| Approximate eye-to-object distance label | Implemented; simulated tests pass; **real-world accuracy not measured** |
| GPU inference without CUDA (ONNX Runtime + DirectML), CPU fallback | Working |
| Guided validation mode that records a test session and writes a report | Working |
| 135 automated tests | All pass |

**Not yet validated:** picking the object a real person is actually looking at (gaze accuracy),
calibration quality with real users, and distance accuracy. These need a live test with a person
and have not been run.

## Tools and models

- **Language / UI:** Python 3.12, PySide6
- **Inference:** ONNX Runtime with DirectML (GPU), OpenCV, NumPy
- **Models:** MediaPipe Face Landmarker (face, eyes, head pose), MobileGaze ResNet-18
  (gaze direction), YOLO-World v2-S (object localisation), CLIP ViT-B/32 (object identification),
  Depth Anything V2 Metric-Indoor Small (distance ratio)
- **Speech:** Windows SAPI voices through `pyttsx3`
- **Testing:** pytest

## Architecture

```mermaid
flowchart LR
    CAM[Webcam frames<br/>latest frame only] --> GZ
    CAM --> DET
    CAM --> DEP

    subgraph GZ[Gaze thread]
        F[Face landmarks<br/>MediaPipe] --> G[Gaze network<br/>ResNet-18 + mirror TTA]
        G --> M[Personal calibration<br/>or uncalibrated ray]
    end

    subgraph DET[Detector thread]
        D[YOLO-World<br/>global + foveal pass] --> T[IoU tracker]
    end

    T --> R[Recognizer thread<br/>CLIP on object crops<br/>accept or abstain]
    M --> A[Gaze to object association<br/>dwell + hysteresis]
    T --> A
    R --> A
    A --> S[Speech gate<br/>say once, re-arm]
    S --> V[Windows voice]

    subgraph DEP[Depth thread, about 3 Hz]
        Z[Depth Anything V2] --> L[Distance label<br/>display only]
    end

    A --> UI[PySide6 UI]
    L --> UI
```

Key design points: a single GPU lock serialises DirectML calls (concurrent calls crashed the
NVIDIA driver on the test machine); the detector localises while CLIP names the object, because
the detector's own labels were right only about 26 % of the time according to the project's notes.

## Results and where they come from

All numbers below are from the project's own reports. "Offline" means photos run through the
pipeline, not a person using the app. The full tables are in [`results/RESULTS.md`](results/RESULTS.md);
the original reports are in the private repository.

| Result | Value | Conditions | Source file |
|---|---|---|---|
| Objects named correctly / wrongly (accepted) | 79 correct, 5 wrong of 102 photos; precision **94.0 %** | Offline, clean photos from Wikimedia Commons, threshold 0.40 | `reports/phase0/recognition_summary.json` |
| Same test, webcam-like degraded images | precision 91.1 % (110 px) and 80.0 % (70 px), but recall drops to 50 % and 23.5 % | Offline, images downscaled to simulate small objects | `reports/phase0/recognition_summary.json` |
| Objects **outside** the vocabulary | 39 of 62 were wrongly given a known name | Offline | `docs/PHASE_0_MASTER_REPORT.md` |
| Frame rate | mean 11.5 fps (median 11.9) | Synthetic camera, AC power, GTX 1650 laptop | `reports/phase0/performance.json` |
| Start-up time | 8.8 s | Same machine | `reports/phase0/performance.json` |
| Memory | about 2.1 GB RAM, 949 MB GPU | Same machine | `reports/phase0/soak_summary.json` |
| 30-minute soak test | 0 errors, no crash, no memory growth | Synthetic camera | `reports/phase0/soak_summary.json` |
| Depth ratio error | 7.5 % median on 8,962 point pairs | Middlebury stereo dataset (public proxy, not a real room) | `reports/depth_model_evaluation.json` |
| Automated tests | 135 passed | Unit, integration and simulated 3D geometry | pytest |

## Current limits

- **Not tested with a real person.** Gaze-to-object accuracy, switching between objects and
  false-speech rate are unmeasured.
- One camera cannot see depth, so two objects in the same direction from the eyes can be confused.
- Webcam gaze has a few degrees of error; objects should be well separated.
- Small or distant objects are often missed. Objects outside the ~59-word vocabulary can be given a
  wrong name (63 % of the test photos).
- The confidence score is not a calibrated probability.
- Windows only. Tested on one machine (8 GB RAM laptop, GTX 1650).
- **Not fully offline:** the MediaPipe library was observed sending usage metrics to Google. The
  app itself stores no camera images.
- The distance label is approximate and must not be used to judge hazards.

## Built with AI assistance

I defined the requirements and key behaviour decisions and tested the results. Much of the code was written with Claude Code.

## Code samples

[`samples/`](samples/) holds two small files from the private code base: `core/coords.py` (frame,
letterbox and display coordinate transforms, IoU) with its 8 tests (they pass: `cd samples` then
`python -m pytest tests`, needs numpy, opencv-python and pytest), and `vocabulary.py` (shown for
reading only; it depends on private config files). The core selection, calibration and
recognition logic is not published.

## Screenshots

See [`screenshots/`](screenshots/) (test data only).

## Licences of third-party components

The project uses third-party models and libraries under their own licences, including
Apache-2.0, MIT, LGPL-3.0 and **AGPL-3.0 (YOLO-World / Ultralytics)**. The Gaze360 dataset behind
the gaze model is intended for research use. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
Those components keep their own licences; nothing here relicenses them.

## Contact

LinkedIn: https://www.linkedin.com/in/youssef-abd-alhafeaz-02b72122a
