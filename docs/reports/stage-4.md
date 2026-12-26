# Stage 4 Report — Tracking, Stabilisation, Reframing, Face Exposure, Export Presets

**Status:** PASS (22/22 Stage 4 QA tests passed; detection backend honestly reports `none_model_required` on OpenCV 5.1 until YuNet ONNX model is supplied)

## What Was Built
- `engine/tracking/subject.py`: `Detection`, `Track`, `bbox_iou`, `SubjectTracker` (IoU + centroid tracking, primary subject selection, occlusion reacquisition, stale pruning), `detect_faces` (supports `cv2.FaceDetectorYN` YuNet ONNX when present, or OpenCV 4.x `CascadeClassifier`), `detect_bodies` (OpenCV 4.x `HOGDescriptor` when available), `get_detector_status()`.
- `engine/effects/stabilise.py`: `estimate_motion()` (Lucas-Kanade optical flow + affine partial 2D), `smooth_transforms()`, `warp_stabilize_frame()` (reflect-padded + border zoom), `compute_reframe_crop()`, `apply_face_exposure()` (feathered localized ROI lift, OFF by default).
- `engine/export/presets.py`: `EXPORT_PRESETS` (`default_h264`, `reels`, `shorts`, `youtube`, `youtube_4k`, `linkedin`), `get_export_preset()`, `build_export_vf()`.
- Fixed QA defect: OpenCV `5.1.0` removed `cv2.CascadeClassifier` and `cv2.HOGDescriptor`. Added clean feature detection + `cv2.FaceDetectorYN` support and graceful fallback reporting.

## Real Commands & Outputs
- `E:\CreatorEngine\.venv\Scripts\python.exe -m pytest E:\CreatorEngine\tests\test_stage4.py -v` → **22 passed in 2.69s**

## Before/After Samples (awaiting visual approval)
- `E:\CreatorEngine\work\samples\stage4\face_exposure.png`
- `E:\CreatorEngine\work\samples\stage4\stabilise_warp.png`

## Known Problems / Notes
- `cv2 5.1.0` lacks `CascadeClassifier`/`HOGDescriptor`; real face detection requires downloading MIT/Apache-licensed `face_detection_yunet.onnx` into `E:\CreatorEngine\models\` (logged in Stage 10 / final checklist).
- Real body detection requires an ONNX model or OpenCV 4.x.
- MediaPipe Python 3.13 wheel not installed yet (deferred until tested).
- All visual effects remain **OFF by default** awaiting visual approval.
