# Smart Locker evaluation

A warmed local run on Apple Silicon with Ultralytics 8.4.218 and yolo26n.pt
processed five repeats of the bundled synthetic JPEG at 19.65 ms mean
latency and 50.89 FPS. The same five-repeat benchmark in the Linux ARM64
Docker image with CPU-only PyTorch measured 59.25 ms and 16.88 FPS.
Both runs characterize YOLO timing on this sample.

The offline suite passed 49 tests on macOS and Linux ARM64 Docker. The
opt-in Gemini test was skipped. A localhost mock HTTP smoke test exercised
health, multipart inspection, and CSV evaluation with one synthetic sample.

The policy and offline service tests use synthetic inputs and mocked vision
results. The prototype still needs an authorized labelled dataset for measured
decision accuracy, false allows, class-level errors, real Gemini latency and
qualitative analysis. Run the evaluator on that dataset using the intended
deployment host and record the dataset split and model versions.
