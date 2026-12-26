
# Efficient Image and Video Watermarking

![512](https://github.com/user-attachments/assets/6544f178-4f99-43ff-850c-9f40db478f35)


Code for my Diploma thesis at Information and Communication Systems Engineering (University of the Aegean, School of Engineering) with title "Efficient implementation of watermark and watermark detection algorithms for image and video using the graphics processing unit" [Link](https://hellanicus.lib.aegean.gr/handle/11610/19672).

**NOTE**: This repository features a highly refactored and optimized version of the original Thesis implementation, with improved algorithms, execution times and many more features such as CUDA support and FFmpeg integration. The deprecated original Thesis code is in the archived repository <a href="https://github.com/kar-dim/Watermarking-GPU/tree/old">old</a> branch.

# Credits and Theoretical Foundation

This implementation is based on the watermarking algorithms proposed by Irene G. Karybali and Kostas Berberidis: [Efficient Spatial Image Watermarking via New Perceptual Masking and Blind Detection Schemes](https://www.icsd.aegean.gr/publication_files/637538981.pdf). The theoretical framework and the mathematical proofs of robustness against attacks are detailed in the original paper.
This repository provides a high performance implementation designed for real-world environments, featuring GPU acceleration, disk images support, and native video container support via FFmpeg.

# Overview

<p align="center">
  <img width="625" height="232" alt="backends" src="https://github.com/user-attachments/assets/4f82798b-d0e1-4ad7-8015-2ba506280575" />
</p>

This project implements and evaluates the performance (execution speed) of image watermarking algorithms on CPU versus GPU. It provides multiple implementations to enable comparisons between compute backends. Watermarks are generated as standard normal distributed matrices (μ=0, σ=1). For cryptographic robustness, a user password is hashed with ```SHA-256``` and this 256-bit value is used as a 256-bit key for the ```ChaCha20 block cipher```. The CSPRNG produces a deterministic stream of random bits. The chosen transform for normal distribution is ```Box-Muller transform```, computed with fixed polynomial approximations and explicit FMA operations and every backend produces the same watermark bit for bit. The GPU backends generate the watermark on the GPU, while the CPU backend uses AVX2/AVX-512 with OpenMP. The watermark strength follows the proposed Prediction Error (ME) mask, which is the main focus of the Thesis. The system supports both embedding and detection of watermarks in disk images and video streams. Video processing is handled via FFmpeg, enabling broad codec and container support, along with advanced features such as GPU-accelerated video decoding (CUDA and OpenCL backends) and hardware encoding (NVENC on CUDA and NVIDIA OpenCL, QSV/AMF on Intel/AMD OpenCL) and 10-bit/HDR (tonemapped) video support.

The repository contains all required source code and dependencies needed to reproduce the benchmarks and experiments.

- Comparative performance analysis between CPU and GPU implementations (see the [benchmark figures](thesis_data/)). The CLI benchmark uses a configurable fixed loop count. The Qt Benchmark tab adapts its measurement time and loop count using the coefficient of variation, which helps stabilize FPS readings across devices.

Implementations are optimized for maximum performance:
- CPU implementation: Uses the ```Eigen``` library for linear algebra operations combined with efficient use of ```OpenMP``` multithreading (reductions, parallel loops). The application utilizes all available logical (or physical, specifically on video embedding) CPU cores for maximum performance. The project is configured to use ```clang``` compiler (clang-cl toolset) instead of MSVC, because it optimizes much better the heavily templated Eigen code.
- GPU implementation: Provides both OpenCL and CUDA backends. All CUDA/OpenCL kernels are 100% custom-built for maximum hardware utilization.
  - CUDA: Warp shuffle techniques, CUB block reductions, shared memory tiling and CUDA Graphs (one launch per frame instead of 6-8) are used in order to improve performance wherever applicable.
  - OpenCL: A custom kernel caching mechanism is implemented (because OpenCL kernels are compiled at runtime), and need special care to reduce extra re-compilations. 
  - All: In order to optimize VRAM usage, custom memory pools are implemented for both backends. The watermark and the strengthened watermark are stored as 16-bit floats (half) to save memory bandwidth, all math is done in 32-bit floats.

### How the prediction error (ME) mask is computed fast

The ME mask predicts every pixel from its p x p - 1 neighbors. The prediction coefficients come from solving a small linear system ```Rx * a = rx```, where every entry of ```Rx``` and ```rx``` is a sum over the whole image of one neighbor pixel multiplied by another neighbor pixel. The direct way builds a big matrix with one row per pixel and multiplies it by its transpose: for p=9 that is 3,320 different sums over all the pixels.

The trick: the sum for neighbors ```a``` and ```b``` only depends on how far apart they are (the shift ```b - a```), not on where they are in the window. The image multiplied by a copy of itself shifted by the same amount gives the same sum, only the few border rows and columns covered by each pair are different. So we compute **one sum per distinct shift** (13, 41, 85 and 145 sums for p=3, 5, 7, 9) over the inner image area, add the small border corrections, and build the whole system from these sums. For p=9 this is about 23x less math, and no matrix multiplication is needed. The system is then solved with a Cholesky decomposition (the GPU converts float partial sums of bounded length to fixed point integers before adding them, integer addition does not depend on the order, so the result is the same on every run on the same device), and the prediction error of each pixel is computed from the coefficients in shared memory tiles.


# Architecture

These diagrams show the image and video paths, threads, multi-GPU batches and the Qt benchmark.

[Images](#image-workflow) · [Video](#video-workflow) · [Video threads and queues](#video-threads-and-queues) · [Multi-GPU batches](#multi-gpu-batches) · [Qt benchmark](#qt-benchmark-workflow)

## Image workflow

**Image formats:** Grayscale/RGB 8-bit JPEG, PNG, BMP, TIFF and WebP.

Single images and batches use the same watermark code. CUDA and OpenCL run on the GPU, Eigen runs on the CPU. GPU batches share whole images between selected devices, with background loading and saving. Embedding saves an image, detection returns a correlation value.

<p align="center">
  <img src="thesis_data/diagrams/image-pipeline.svg" width="100%" alt="Image workflow: single input or a batch shared across selected GPUs, image decoding, CUDA or OpenCL GPU processing or Eigen CPU processing, then image saving or detection correlations." />
  <br><em>The image path in each build. Detection returns the correlation after the watermark step and saves no file.</em>
</p>

## Video workflow

CUDA tries NVDEC, OpenCL tries D3D11VA and Intel QSV. If setup or the first-frame check fails, the app uses CPU decoding. CUDA and OpenCL process frames on the GPU, Eigen uses the CPU. Encoding is chosen separately, either CPU or the selected GPU's hardware encoder.

<p align="center">
  <img src="thesis_data/diagrams/video-pipeline.svg" width="100%" alt="Video workflow: NVDEC or D3D11VA and Intel QSV decoding with CPU fallback, 8-bit SDR frames, CUDA or OpenCL GPU watermarking or Eigen CPU watermarking, then CPU or NVENC, QSV or AMF encoding. Detection accepts 8-bit SDR input and ends before encoding." />
  <br><em>The video path in each build. The GPU encoder is NVENC on NVIDIA, QSV on Intel and AMF on AMD. Frames from the CPU decoder that need an SDR conversion get it on the CPU, before the upload.</em>
</p>

## Video threads and queues

Each video worker has a processing thread and a separate thread for encoding and writing the file. The decode pump feeds FFmpeg, drains ready frames and schedules the watermark work. The encoder can work on earlier frames while the processing loop handles later ones. A multi-GPU batch runs a separate pipeline on each active GPU.

An eight-item queue holds owned video frames and audio or subtitle packets. If it fills, the processing thread waits. OpenCL hardware decoding also holds two frames ahead and starts GPU copies before those frames are used. With OpenCL, the GPU can start the next frame while the encode thread waits for the previous one to be copied back, and up to two detections can be pending. Detection returns results without starting the encode thread.

<p align="center">
  <img src="thesis_data/diagrams/video-architecture.svg" width="100%" alt="Inside each video worker: a processing thread runs the decode pump and watermark work. Owned frames and audio or subtitle packets pass through an eight-item queue to a separate encode and write thread. Each active batch GPU runs its own pipeline. Detection has no encode thread." />
  <br><em>The two threads of a video worker. Audio and subtitle packets use the same queue as the frames and skip the encoder. How much the GPU work overlaps depends on the device, the codec and the frame copies.</em>
</p>

See [Video Encoding Pipeline](#video-encoding-pipeline) for codec, color and frame handling details.

## Multi-GPU batches

Image and video batches use a shared file queue. Each selected GPU takes a whole file and runs its own pipeline, using the build's CUDA or OpenCL backend. Eigen uses one CPU worker. CPU decoding and encoding still share the available CPU time.

For the final video, an idle GPU can start a second attempt. The first complete output is kept and the other attempt is stopped. This is on by default and can be disabled. Image batches do not start backup attempts.

<p align="center">
  <img src="thesis_data/diagrams/batch-architecture.svg" width="100%" alt="Multi-GPU batches: one shared file queue feeds independent GPU workers, each with its own session and buffers. Each worker loads or decodes a file, embeds or detects its watermark, then saves or encodes the result. Optional final-video acceleration keeps the first complete output and discards the other attempt." />
  <br><em>One queue for every selected GPU. For the final video, only the first complete video is kept, the other attempt stops and its temporary file is deleted.</em>
</p>

## Qt benchmark workflow

The Qt Benchmark tab tests embedding and detection across six bundled images, four prediction windows and six PSNR levels (10 to 60 dB in 10 dB steps). Loading, pixel preparation and previews run outside the timers. The diagram shows how each step is timed and how the final score is calculated.

<p align="center">
  <img src="thesis_data/diagrams/ui-benchmark.svg" width="100%" alt="Qt benchmark workflow: prepare the selected backend and images, test 144 image, prediction-window and PSNR combinations, time embedding and detection, update the preview, and calculate the score from geometric-mean FPS." />
  <br><em>The images are 18x18, 512x512, 480p, 720p, 1080p and 4K, p is 3, 5, 7 or 9. Stopping the run gives no score.</em>
</p>

<details>
<summary>Regenerate the diagrams</summary>

Edit [tools/generate_diagrams.py](tools/generate_diagrams.py), then run these commands from the repository root with Python 3.10 or newer. The published figures use the [CMU Serif](https://ctan.org/pkg/cm-unicode) font, without it matplotlib's own Computer Modern font is used. `--check` compares the files with a new run, it needs the same font and matplotlib version. The colors and fonts of all figures are in [tools/figure_style.py](tools/figure_style.py).

```powershell
python -m pip install -r tools/requirements.txt
python tools/generate_diagrams.py
python tools/generate_diagrams.py --check
```

</details>

# Run the pre-built binaries

Get the latest binaries [here](https://github.com/kar-dim/Watermarking-Accelerated/releases) for Eigen, OpenCL or CUDA platform. The binaries contain:
- The CLI (command line) application.
- The embedded CUDA/OpenCL/Eigen implementations of the watermarking algorithms.
- The Qt application for single-image and single-video watermarking, image and video batches, and backend benchmarking.
- Bundled benchmark images. Use your own files for video operations.

The CLI application:
   - Embeds the proposed Prediction-Error mask once for a single image, writes the requested output file, and reports total image time including load, watermark setup, embed, and save.
   - Supports image and video batches. Image batches process a folder in parallel. Video batches share whole files between selected GPUs, with progress, cancellation and a separate detection CSV for each file. Eigen uses one CPU worker.
   - Provides a separate `--bench` mode for repeated ME embedding and detection measurements and CSV output. Add `--bench-save` to save the benchmark images.

Detection scores in the UI and CLI are correlation percentages rounded to one decimal place, for example `98.5%`. They can be negative and are not confidence estimates. Exported detection CSV files keep the raw correlation coefficients at full precision.

The Qt application:
  - **Single image:** choose Embed or Detect, an image, password, and p. Embed also lets you set PSNR, compare the original and watermarked result with a draggable divider, pan and zoom the preview, then save the result. The comparison respects EXIF orientation. Detect shows the correlation with a resizable input preview without writing a file. Drop supported images into the window to select the first one. Changing embed settings keeps the previous comparison visible until you preview again.
  - **Single video:** embed or detect with automatic decoding, a watermark interval, CPU or hardware encoding, and editable FFmpeg encoder options. Hardware options start with the selected GPU's vendor defaults, edits are kept separately for each GPU while the app is open. Source details are read in the background when a file is selected, without starting the GPU pipeline. The tab shows progress, FPS, elapsed time, ETA and an optional processing preview. Detection shows recent correlations and exports all sampled frames to CSV. Cancel stops the job and preserves an existing output file.
  - **Batch images:** add or drop images and folders, remove selected files or clear the queue, then choose an output folder for Embed. Detect shows one correlation per image. Choose one or more **Devices** in the tab, each GPU processes whole images with its own session, prefetching and background saves. Rows show their device, existing output names receive numbered suffixes and incomplete saves are discarded. The elapsed timer stays visible after completion. Cancel stops taking new images and finishes work already in flight.
  - **Batch videos:** add or drop files and folders, choose Embed or Detect, an output folder and one or more **Devices**. One worker per selected GPU takes the next whole file, Eigen uses one CPU worker. The queue shows progress and the actual device, with a live elapsed timer for the batch. Hardware encoder options can be edited separately for each selected device. Skip selected running rows, or Cancel the batch. **Accelerate final video** is on by default, an idle selected GPU can restart the last active file and only the first complete result is kept. Turn it off if the extra work slows CPU encoding or disk access. Embed writes MKV/MP4, Detect writes one CSV per input. Existing files are preserved with numbered names, incomplete outputs are discarded. Folder discovery is nonrecursive and batch has no preview.
  - **Benchmark:** runs the predefined image, p, and PSNR sweep, shows the live watermarked image and timings, and can be stopped without a score dialog. A completed run presents the final score in a dialog. The score uses the geometric mean of the two pipelines, scaled by a constant ($C=10$) for readability:

$$\text{Score} = C \cdot \sqrt{\text{FPS}_{\text{embed}} \cdot \text{FPS}_{\text{detect}}}$$

**NOTE**:
1. The CLI uses the proposed mask for single images, batches, video, and its `--bench` mode.
2. Standard configurations require **AVX2**. CPU image helpers automatically use AVX-512 when the CPU and OS support it, including in CUDA and OpenCL builds. For Eigen builds only, if CPU is AVX-512 capable, select **EIGEN_AVX512_Release** or **EIGEN_AVX512_Debug** build in Visual Studio which improves watermark calculations performance for compatible CPUs.

The CLI accepts command-line options only. Values can use `--key value` or `--key=value`, for example `--p 5`, `--psnr=42`, or `--gpu_device_id 1`. The duplicated `mode`, `path` and `devices` names must include their `image` or `video` group, for example `--image.mode`, `--video.path` or `--image.devices`. Other options also accept a group prefix, such as `--global.p` or `--compute.gpu_device_id`. Run `Watermarking-CLI.exe --help`, or run without arguments, for the complete list and defaults.

Image and video operations require an explicit `--watermark_password`. The defaults are `p=3`, PSNR 40 dB, and image mode `single`, supply the input and destination paths for an image embed:

```powershell
Watermarking-CLI.exe --image.path samples/images/720p.png --output_path 720p_watermarked.png --watermark_password "your-password"
```

For the repeated benchmark, use `Watermarking-CLI.exe --bench --benchmark_loops 100`. Benchmarks use a fixed password unless `--watermark_password` is supplied. CLI commands exit without an interactive pause, `--no-pause` remains accepted for existing scripts.

| Option | Description |
|---|---|
| `--image.mode` | `single` (default), `batch_embed`, or `batch_detect`. Single mode embeds ME once and saves to `--output_path`. Batch modes process images in `--image.path`, embedding writes to its `watermark_output` subdirectory. |
| `--image.path` | Input image, or input directory for batch mode. |
| `--output_path` | Required destination filename for single mode. The input image cannot be overwritten. |
| `--watermark_password` | Password used to generate the deterministic watermark. Required for image/video operations. |
| `--display_fps` | Show the per-frame time of single video detection as FPS (`true`, default) or seconds (`false`). |
| `--p` | Prediction window size: 3 (default), 5, 7, or 9. Images and frames must be at least `p x p` pixels. |
| `--psnr` | Positive, finite embed PSNR in dB (default: 40). Higher values reduce watermark strength and can make detection harder. |
| `--benchmark_loops` | Positive measured iteration count for `--bench` only. Defaults to 100 on Eigen and 1000 on GPU backends. |
| `--benchmark_output_path` | CSV destination for `--bench` (default: `thesis_data/BACKEND.csv`). Use a separate file to preserve another device's results. |
| `--list-gpu` | Print `index: GPU name` for this backend and exit before compute initialization or processing. Eigen reports that it has no GPU devices. |
| `--gpu_device_id` | Zero-based CUDA/OpenCL GPU index (default: 0). Image and video batches reject an unavailable index, other operations fall back to 0. |
| `--image.devices` | Comma-separated image batch GPU indices, for example `0,1`. Defaults to `--gpu_device_id`. Duplicate or unavailable indices are rejected. Eigen accepts one CPU worker. |

**Video-only options:**

Providing `--video.path` selects video processing. For example, to detect a watermark:

```powershell
Watermarking-CLI.exe --video.path your-videos/input.mkv --video.mode detect --watermark_password "your-password"
```

To process a folder sequentially on the selected device:

```powershell
Watermarking-CLI.exe --video.path your-videos --video.mode batch_embed --output_directory watermarked-videos --output_format mkv --watermark_password "your-password"
Watermarking-CLI.exe --video.path watermarked-videos --video.mode batch_detect --output_directory detection-reports --watermark_password "your-password"
```

Use `--list-gpu` to find device indices, then select batch GPUs with `--image.devices 0,1` or `--video.devices 0,1`. Both default to `--gpu_device_id`. Each worker uses the build's backend on its selected GPU. CUDA keeps nvJPEG for compatible JPEG files, OpenCL image codecs use the CPU, Eigen uses one CPU pipeline.

Video batches accept a file or folder. Without `--output_directory`, output goes to `watermark_output` beside the input file or inside the input folder. Existing outputs are kept and names are numbered when needed. Final-video acceleration is on by default, use `--accelerate_final false` to disable the second attempt on an idle GPU. Image batches do not start backup attempts.

Ctrl+C cancels the batch. Image batches finish images already processing or saving, video batches discard incomplete output. Exit codes are 0 on success, 1 if any file failed, or 130 after cancellation.

Images with too little variation in brightness, such as solid color images (black frames for example), cannot be watermarked. Videos report how many selected frames were skipped and fail if none of the selected frames can be watermarked.

In the UI, each batch tab has a **Devices** picker, video batch **Encoder options for** selects whose hardware settings you edit. CLI hardware options apply to every selected GPU. Video workers keep hardware decoding and encoding on their selected GPU, with CPU decoder fallback. Processing errors can try each remaining GPU once and unavailable devices leave the batch. Batches limit image load/save concurrency and set a CPU thread budget for codecs that honor it. Shared CPU, disk and PCIe bandwidth can limit scaling.

| Option | Description |
|---|---|
| `--video.mode` | `embed` (default), `detect`, `batch_embed` or `batch_detect`. Embedding re-encodes the watermarked video. |
| `--video.path` | Input video filename, or a folder for batch modes. Folder discovery reads common video extensions without entering subfolders. Uses the common password, p, PSNR, timing, and device options above. |
| `--watermark_interval` | Embed or detect every Nth frame (N >= 1, default: 1). Other frames pass unchanged to the encoder when embedding, or are skipped when detecting. |
| `--hw_encoder` | Use hardware encoding on CUDA/OpenCL (`false` by default). Uses `--hw_encode_options` instead of `--encode_codec_options`. The default encoder follows the selected GPU: NVENC on NVIDIA, QSV on Intel, AMF on AMD. Eigen uses CPU decoding and encoding. |
| `--encode_output_path` | Required `.mkv` or `.mp4` destination filename for video embedding. Use `--video.mode detect` to detect without writing a video. |
| `--output_directory` | Batch output folder. Defaults to `watermark_output` under the input folder, or beside a single input file. Outputs never replace an existing file. |
| `--output_format` | Batch Embed container, `mkv` (default) or `mp4`. Batch Detect always writes CSV reports with raw correlation coefficients. |
| `--video.devices` | Comma-separated batch GPU indices, for example `0,1`. Defaults to `--gpu_device_id`. Duplicate or unavailable indices are rejected. Eigen accepts one CPU worker. |
| `--accelerate_final` | Let an idle selected GPU restart the final active file (`true` by default). Attempts use separate temporary files, only the first finalized and published result wins. Skip and Cancel reach both attempts. |
| `--encode_codec_options` | Software encoder and quality options. Default: `-c:v libx265 -preset medium -crf 20`. Quote the whole value when passing it on the command line. |
| `--hw_encode_options` | Hardware encoder and quality options, used only when `--hw_encoder true`. Defaults are listed below. Quote the whole value. Encoding and decoding can independently use hardware acceleration. |

# Video Encoding Pipeline

The application uses the **FFmpeg libraries (libav\*)** directly, no `ffmpeg.exe` is required or invoked. Inputs can use any supported video container. An input is one local video file, playlists and scripts that open other files are refused, and so are frames above 67 megapixels (8192x8192). Outputs are limited to **MKV and MP4**, and the UI suggests MKV for wider track support. It decodes the input, watermarks selected luma frames, re-encodes the video, and remuxes compatible audio and subtitle streams. Incompatible audio stops the encode. Text subtitles may be converted, unsupported subtitles and non-MKV attachments are dropped with a message. Matroska attachments, chapters, and metadata are preserved where the output container supports them. Decoded frame PTS and durations are forwarded to the encoder and invalid output video DTS is repaired before muxing.

Decoding is automatic: CUDA tries NVDEC, OpenCL tries D3D11VA and then QSV on Intel. Unsupported hardware decoding or failed startup checks use CPU decoding and GPU upload. OpenCL hardware decoding requires D3D11 sharing. Eigen uses CPU decoding and encoding.

Encoding uses the CPU by default. On CUDA/OpenCL, `--hw_encoder` enables NVENC (NVIDIA), QSV (Intel) or AMF (AMD), independently of the decoder. Hardware encoder failures or errors during processing stop the job, discard the temporary output and leave an existing destination unchanged.

| GPU | Default hardware options |
|---|---|
| NVIDIA | `-c:v hevc_nvenc -preset p2 -tune hq -cq 28 -b:v 0` |
| Intel | `-c:v hevc_qsv -global_quality 20` |
| AMD | `-c:v hevc_amf -quality balanced -rc cqp -qp_i 22 -qp_p 22 -g 120 -vbaq 0` |

These are rough quality matches, results vary by video and GPU. B-frame selection is left to each encoder.

You can customize the video codec and its quality settings via the ```encode_codec_options``` / ```hw_encode_options``` parameters described above.

### Equivalent FFmpeg CLI command (for reference)

The pipeline is functionally equivalent to the following FFmpeg CLI invocation. This is provided purely for documentation purposes, the application does **not** call `ffmpeg.exe`. NOTE: ffmpeg normally requires `-framerate` option when `rawvideo` is used, but because we use libav directly, we control PTS/DTS handling, and thus both CFR **AND** VFR are supported.

```
ffmpeg -y -f rawvideo
  -pix_fmt <yuv420p|yuv422p|yuv444p>
  -s <width>x<height>
  -i -
  -i <input_video_file>
  <encoder_options>
  -c:s copy -c:a copy
  -map 1:s? -map 0:v -map 1:a?
  <output_file>
```

- `-f rawvideo -pix_fmt <yuv420p|yuv422p|yuv444p>`: Raw 8-bit planar YUV input from stdin (watermarked frames), with the chroma resolution described below.
- `-i -`: Watermarked video frames piped from the application.
- `-i <input_video_file>`: **USER SUPPLIED** original source file (audio/subtitles remuxed from here).
- `<encoder_options>`: **USER SUPPLIED** codec, preset, and quality flags from ```encode_codec_options``` (or ```hw_encode_options``` when hardware encoding is enabled).
- `-c:s copy -c:a copy`: Audio and subtitle streams copied without re-encoding.
- `-map 1:s? -map 0:v -map 1:a?`: Video from the watermarked stream, audio/subtitles from the original input.
- Muxing uses FFmpeg's default interleave limit (10 seconds, `max_interleave_delta` ffmpeg option), keeping buffering finite for empty or sparse auxiliary streams. Encoder options cannot override this limit.
- `<output_file>`: **USER SUPPLIED** — destination path set via ```encode_output_path```.

**Video formats:**

- **Bit depth:** 8-bit and 10-bit input is supported, frames are processed at 8 bits. Requesting 10-bit output adds no extra precision.
- **Chroma:** SDR keeps 4:2:0, 4:2:2 or 4:4:4 when the encoder supports it, otherwise conversion to 4:2:0 is reported. HDR and grayscale output use 4:2:0.
- **HDR:** Mobius tone mapping converts HDR to BT.709 SDR. CUDA/OpenCL handle limited-range BT.2020 PQ, 4:2:0, 10-bit HDR on the GPU, other HDR uses CPU filters.
- **Interlaced video:** Frames flagged as interlaced are deinterlaced before the watermark is added or detected, and the output is progressive with the same frame rate.
- **Dimensions:** Must match the output chroma layout, 4:2:0 requires even width and height.
- **Detection:** Accepts only 8-bit SDR, with any chroma layout, and reads only luma (Y).

# License and Distribution

The application uses [GPL version 3](LICENSE). The included FFmpeg build is GPL v3 or later and retains libx264 and libx265. Third-party components retain their own licenses. [The license inventory](LICENSES/README.md) and [third-party notices](THIRD_PARTY_NOTICES.md) contain the collected texts. The Sofia Sans font remains under [SIL OFL 1.1](Watermarking-UI/assets/fonts/OFL.txt).

# How to Build

This project is built using **Visual Studio** and consists of a **solution with various projects**.

- Watermarking-Core: The Core of this project, implements the algorithms for each backend. It also implements a fast, efficient, secure and deterministic watermark generation: CUDA/OpenCL kernels on the GPU, AVX2/AVX-512 with OpenMP on the CPU, with identical results. It is built as a **static library**.
- Watermarking-CLI: The sample command line application that interacts with the Core project to embed and detect watermark in images and video.
- Watermarking-UI: The Qt application for single images and videos, image and video batches, and performance measurements.
- Watermarking-Core-tests: GoogleTest suite for the Core project. Runs from the build output folder, using bundled image samples and generated temporary 10-bit video.

### Solution Configurations

The solution provides multiple build configurations, each targeting a specific backend:

| Configuration    | Backend     | Notes                                       |
|------------------|-------------|---------------------------------------------|
| `CUDA_Release`         | CUDA    | Recommended for systems with NVIDIA GPUs. Faster than OpenCL backend, adds support for CUDA HW accelerated video decoding. Builds a fat binary with SASS and PTX for Turing (sm_75), Ampere (sm_80, sm_86), Ada (sm_89), Hopper (sm_90) and Blackwell (sm_120), other GPUs JIT from the closest PTX |
| `CUDA_Debug`           | CUDA    | Use for debugging CUDA-specific code        |
| `OPENCL_Release`       | OpenCL  | Recommended for systems without NVIDIA GPUs. Provides GPU acceleration across a wide range of hardware (NVIDIA, AMD, Intel, etc.) and delivers better performance than the CPU backend, though typically slower than the CUDA implementation |
| `OPENCL_Debug`         | OpenCL  | Use for debugging the OpenCL implementation |
| `EIGEN_Release`        | Eigen   | Optimized CPU-based implementation used for its maximum compatibility. Clang compiler is used (clang-cl) for maximum performance [<img width="48" height="48" alt="DragonMedium" src="https://github.com/user-attachments/assets/1a920f45-facc-44f6-bfd0-d6aa864cc4c2" />](https://clang.llvm.org/) |
| `EIGEN_Debug`          | Eigen   | Use for debugging CPU implementation [<img width="48" height="48" alt="DragonMedium" src="https://github.com/user-attachments/assets/1a920f45-facc-44f6-bfd0-d6aa864cc4c2" />](https://clang.llvm.org/) |
| `EIGEN_AVX512_Release` | Eigen   | Optimized CPU implementation for processors with AVX-512 [<img width="48" height="48" alt="DragonMedium" src="https://github.com/user-attachments/assets/1a920f45-facc-44f6-bfd0-d6aa864cc4c2" />](https://clang.llvm.org/) |
| `EIGEN_AVX512_Debug`   | Eigen   | Debug CPU implementation for processors with AVX-512 [<img width="48" height="48" alt="DragonMedium" src="https://github.com/user-attachments/assets/1a920f45-facc-44f6-bfd0-d6aa864cc4c2" />](https://clang.llvm.org/) |


## Build Instructions

1. Install **Git** and **Git LFS** for the large library binary dependencies, then run `git lfs install`.
2. Clone this repository: `git clone https://github.com/kar-dim/Watermarking-Accelerated`.
3. Install Visual Studio's C++ tools and a Windows SDK. CUDA/OpenCL projects select the **MSVC v145** toolset. Eigen projects select **LLVM/clang-cl** (`ClangCL`) with OpenMP. CUDA builds import the **CUDA Toolkit 13.4** Visual Studio build customizations. For the GUI, install **Qt 6.12.0, msvc2022_64** and configure the Qt VS Tools version entry as `6.12.0_msvc2022_64`.
4. Open `Watermarking-Thesis.sln` in Visual Studio with those tools installed.
5. In the **Solution Configurations** dropdown (top toolbar), select your configuration (e.g. `CUDA_Release`) or use **Batch Build** to select multiple configurations.
6. Build the solution via **Build > Build Solution**.

MSBuild automatically imports [Directory.Build.targets](Directory.Build.targets) for the projects. Before compilation, it runs the repository's `format.bat` to format project sources. Pass `/p:WatermarkingFormatOnBuild=false` to disable this step. Executables also receive the shared UTF-8 manifest.

CUDA Release compiles six GPU targets with `--threads 0`, letting NVCC choose its parallel compile limit from the available CPU count. Launch wrappers use a light kernel header, HDR lookup tables stay with the tone-mapping kernels.


| Backend | Dependencies |
|---------|--------------|
| **All** |	`Microsoft Visual C++ CRT (msvcp140*.dll, vcruntime140*.dll, concrt140*.dll, etc.)`, `FFmpeg libav dll`, `zlib1.dll`, `libpng16.dll`, `jpeg62.dll`, `tiff.dll`, `libwebp.lib` (static lib) |
| **CUDA** | `nvjpeg64_13.dll` (from CUDA Toolkit), `vcomp140.dll` (Microsoft OpenMP) |
| **OpenCL** | `OpenCL.dll` (system drivers), `vcomp140.dll` (Microsoft OpenMP) |
| **Eigen** | `libomp.dll` (clang's OpenMP) |
| **GUI (all backends)** | Qt 6.12.0 DLLs, platform/image-format plugins and translations, deployed by `windeployqt --no-opengl-sw` |

**NOTES:**
- OpenCL implementation: The [OpenCL Headers](https://github.com/KhronosGroup/OpenCL-Headers), [OpenCL C++ Bindings](https://github.com/KhronosGroup/OpenCL-CLHPP) and [OpenCL Library file](https://github.com/KhronosGroup/OpenCL-SDK) are already included and configured for this project.
- CUDA implementation: The projects are configured for CUDA Toolkit **13.4**. Release kernels target Compute Capability 7.5 (sm_75) and newer. `CUDA_Debug` currently targets sm_89 only for faster builds.
- Image libraries ([libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo), [libpng](https://github.com/pnggroup/libpng), [zlib-ng compat](https://github.com/zlib-ng/zlib-ng), [libtiff](https://gitlab.com/libtiff/libtiff) and [libwebp](https://github.com/webmproject/libwebp)) are included and utilized internally by CImg for loading and saving of images for all backends.
- FFmpeg and image-library DLLs are copied from the vendored dependencies. Microsoft Visual C++ runtime DLLs are copied from Visual Studio's REDIST directory when available. Release CUDA/OpenCL builds also copy `vcomp140.dll`. Eigen builds copy `libomp.dll` from the configured LLVM installation. OpenCL and NVIDIA GPU drivers are supplied by the target system.
- File and folder names with non-ASCII characters (for example Greek) work in the CLI and the Qt application: every executable runs with the UTF-8 process code page (```utf8.manifest```, Windows 10 version 1903 or newer).

# Libraries/Tools Used

- [Eigen](https://eigen.tuxfamily.org/index.php?title=Main_Page): A C++ template library for linear algebra.
- [FFmpeg](https://www.ffmpeg.org/): A complete, cross-platform solution to record, convert and stream audio and video.
- [CImg](https://cimg.eu/): A C++ library for image processing.
- [cub](https://github.com/NVIDIA/cccl): A lower-level CUDA library designed for speed-of-light parallel algorithms. Used for device-wide, block-wide, and warp-wide reductions.
- [nvJPEG](https://developer.nvidia.com/nvjpeg): NVIDIA's high-performance GPU-accelerated library for decoding, encoding and transcoding JPEG format images (CUDA only).
- [Intel VTune Profiler](https://www.intel.com/content/www/us/en/develop/tools/vtune-profiler.html) and [AMD uProf](https://developer.amd.com/amd-uprof/): Used to profile CPU performance.
- [NVIDIA Nsight Systems](https://developer.nvidia.com/nsight-systems) and [NVIDIA Compute](https://developer.nvidia.com/nsight-compute): Used to profile overall system-wide CUDA performance, and to individually profile specific CUDA kernels with detailed performance metrics.


# Benchmarks

This section includes performance comparisons between the three backends: CPU (Eigen), CUDA, and OpenCL. The benchmarks measure the throughput (in Frames Per Second) of the watermarking algorithm across various resolutions (480p to 4K) and window sizes (p=3,5,7,9). Two kind of benchmarks are done:
- The first set is generated by running the automated CLI benchmark with ```1000``` loops for GPU backends and ```100``` loops for the CPU backend, for each benchmark image in the ```samples``` directory. It is run on a machine with the below Hardware specs:
    - CPU: AMD Ryzen 7 7800X3D (8-Core)
    - GPU: NVIDIA RTX 4070 SUPER (12 GB VRAM)
    - RAM: 32 GB DDR5 @ 6000 MHz (2x16GB)
- The second set uses the Benchmark tab of the Qt application. While currently tested on a limited selection of hardware, we aim to expand this list significantly. Community submissions are of course welcome!

## CLI Benchmark

The CLI benchmark sweep can be reproduced automatically from the repository root:

```powershell
python tools/benchmark.py --run
```

This runs the CUDA and OpenCL Release CLIs with 1000 loops per measurement and the Eigen/CPU `EIGEN_AVX512_Release` CLI with 100 loops (on a CPU without AVX-512, add `--eigen-avx2` to use `EIGEN_Release`). Pass `--loops N` to `tools/benchmark.py --run` to set the same positive loop count for all three backends. Each CLI's ```--bench``` mode benchmarks ME embedding and detection for p=3,5,7,9 using the 480p, 720p, 1080p, and 4K sample images. Raw results are written to ```thesis_data/cuda.csv```, ```thesis_data/opencl.csv```, and ```thesis_data/eigen.csv```, after which figures 1–4 are regenerated. To redraw the figures without rerunning the benchmarks, use ```python tools/benchmark.py --figures```. A GPU can be selected with ```--cuda-device-id N``` and ```--opencl-device-id N``` when using ```--run``` (separate options because CUDA and OpenCL number the devices differently, OpenCL also lists integrated GPUs and enumerates GPU devices only).

The published CPU bars are the median of three sweeps, made with `python tools/benchmark.py --run --backend eigen --repeats 3`. For each case, `--repeats N` (an odd number) keeps the row of the run with the median FPS.

To list the OpenCL GPU names and their selection indices without running a benchmark:

```powershell
.\x64\OPENCL_Release\Watermarking-CLI.exe --list-gpu
# Alternatively: python tools/benchmark.py --list-gpu --backend opencl
```

Example usage to select the OpenCL device index = 1 (starts from 0) which is the "Intel(R) Arc(TM) A380 Graphics" in this example and produces the opencl_arc_a380.csv file and the figures:

```powershell
python tools/benchmark.py --run --backend opencl --opencl-device-id 1 --result-name opencl_arc_a380 --no-figures
python tools/benchmark.py --ui-figure
```

The A380 sweep uses 1000 loops per measurement and writes [opencl_arc_a380.csv](thesis_data/opencl_arc_a380.csv). `--no-figures` keeps CLI figures 1–4 unchanged. The UI figure command updates only 5.png from `ui_bench.csv`. The figures need `matplotlib`, install it with `python -m pip install -r tools/requirements.txt`.

The four figures use the same scale.

p = 3            |  p = 5
:-------------------------:|:-------------------------:
![Benchmark 1](thesis_data/1.png) | ![Benchmark 2](thesis_data/2.png)
p = 7            |  p = 9
![Benchmark 3](thesis_data/3.png) | ![Benchmark 4](thesis_data/4.png)

## GUI Benchmark Results

See [Qt benchmark workflow](#qt-benchmark-workflow) for the measurement steps and score calculation.

![GUI Benchmark Results](thesis_data/5.png)


## GUI Screens

Preview | Detail
:-------------------------:|:-------------------------:
**Single image comparison**<br>![Single image comparison](thesis_data/6.png) | **Zoomed comparison**<br>![Zoomed single image comparison](thesis_data/7.png)
**Batch in progress**<br>![Batch image queue in progress](thesis_data/8.png) | **Batch videos (Multi GPU)**<br>![Batch videos (Multi GPU)](thesis_data/9.png)
**Benchmark in progress**<br>![Benchmark in progress](thesis_data/10.png) | **Benchmark score**<br>![Completed benchmark score](thesis_data/11.png)
