# Changelog

All notable changes to this project are documented here. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `hlg_ootf` and `hlg_ootf_tensor` turn the scene light of HLG video into display light, and `hlg_system_gamma` gives their gamma. Apply them after the HLG curve and before tone mapping, or the picture has the wrong contrast.

### Changed

- `numr` 2.0 and `boostr` 0.16 are required.

### Fixed

- `hdr_plan` now scales PQ sources by their fixed peak of 10,000 cd/m², so tone-mapped PQ video is no longer up to ten times too dark.
- `vidr-remaster` no longer hangs when a codec or model panics during the encode pass.

## [0.1.3] - 2026-12-14

### Added

- `OutputMux::start_video_with_facts` writes a video-only MP4 or MKV output with global metadata and validated chapters.
- `Rav1rEncoder::send_host` and `Rav1rEncoder::flush_packets` encode host frames directly with per-frame durations and forced keyframes for variable frame rate recording.
- `vidr::frame::rgba8_to_nv12_into` converts RGBA8 buffers to NV12 host frames using fixed-point BT.601 or BT.709 coefficients without GPU copies.

### Changed

- `Rav1rEncoder` enables tile threading up to 16 tiles in low-latency mode for frames at least 640x480 pixels.
- `vidr::media` re-exports `containr` chapter and metadata types (`Chapter`, `ChapterSource`, `MetadataData`, `MetadataItem`, `MetadataKey`, `MetadataScope`).

## [0.1.2] - 2026-12-07

### Added

- `OutputMux::start_video`: write a video-only MP4 or MKV output with no source file or copied tracks.

### Changed

- `mkv` input: accepts Matroska tracks with header-stripped or zlib frames.
- `mkv` input: applies a Matroska crop after decode.
- Updated dependencies to `containr 0.1.2`, `numr 1.0`, and `boostr 0.12`.

## [0.1.1] - 2026-11-06

### Changed

- `README`, crate description: state what the crate does.

## [0.1.0] - 2026-11-05

First release. `vidr` and `vidr-remaster` share one version.

### Added

`vidr` features:

- `nvdec`: decode H.264, HEVC, VP9, and AV1 on NVIDIA GPUs, at 8 or 10 bits.
- `nvenc`: encode H.264, HEVC, and AV1 on NVIDIA GPUs that list them.
- `vulkan-video`: decode H.264, HEVC, VP9, and AV1, and encode H.264 and HEVC, on Vulkan GPUs. It has run on NVIDIA only. Encode refuses B-frames.
- `dav1d`: decode AV1 on the CPU.
- `cpu-av1`: encode AV1 on the CPU.
- `openh264`, `openh264-cisco`: decode and encode H.264 Baseline on the CPU.
- `cpu-vp9`: decode VP9 on the CPU.
- `cpu-hevc`: decode HEVC Main and Main 10 on the CPU.
- `mp4`, `mkv`: read MP4, MOV, Matroska, and WebM, and write MP4 and MKV. Output copies audio, text subtitles, chapters, and metadata.
- `frame`: convert NV12 and P010 to RGB and back on the GPU.
- `pipeline`: run decode, transform, and encode on three threads.

`vidr-remaster` command:

- Models: `fast`, `realesrgan`, and `purevision`, on CUDA or the CPU. On WebGPU, only `fast` has run.
- Output check: the output keeps the source's frame count and timing, or the run fails.
- Records: each output gets a provenance sidecar, and each run writes `report.json`.
