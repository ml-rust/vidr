//! Video-only outputs started through [`OutputMux::start_video`], with no
//! source file.

use containr::TrackKind;
use vidr::Rational;
use vidr::encode::{EncodeCodec, EncodedPacket};
use vidr::media::{Input, OutputKind, OutputMux, VideoOutput};

use super::support::{create, scratch_path};

/// Minimal valid `avcC` configuration record (Baseline profile, 4-byte NAL length).
const AVCC: &[u8] = &[
    0x01, 0x42, 0x00, 0x1e, 0xff, 0xe1, 0x00, 0x04, 0x67, 0x42, 0x00, 0x1e, 0x01, 0x00, 0x04, 0x68,
    0xce, 0x3c, 0x80,
];

fn write_and_verify_video_only(kind: OutputKind) {
    let time_base = Rational::new(1, 30).unwrap();
    let video = VideoOutput::new(EncodeCodec::H264, AVCC.to_vec(), 320, 240, time_base);
    let path = scratch_path("video_only", kind.extension(), kind.extension());

    let mut mux = OutputMux::start_video(create(&path), kind, video)
        .unwrap_or_else(|error| panic!("start_video {kind}: {error}"));
    let packets = [
        EncodedPacket {
            data: vec![0x00, 0x00, 0x00, 0x02, 0x65, 0x88],
            pts: 0,
            dts: 0,
            duration: 1,
            keyframe: true,
        },
        EncodedPacket {
            data: vec![0x00, 0x00, 0x00, 0x02, 0x41, 0x9a],
            pts: 1,
            dts: 1,
            duration: 1,
            keyframe: false,
        },
        EncodedPacket {
            data: vec![0x00, 0x00, 0x00, 0x02, 0x41, 0x9b],
            pts: 2,
            dts: 2,
            duration: 1,
            keyframe: false,
        },
    ];
    for packet in &packets {
        mux.write_video(packet)
            .unwrap_or_else(|error| panic!("write_video {kind}: {error}"));
    }
    mux.copy_pending(Rational::new(3, 30).unwrap())
        .unwrap_or_else(|error| panic!("copy_pending {kind}: {error}"));
    mux.finish()
        .unwrap_or_else(|error| panic!("finish {kind}: {error}"));

    let input = Input::open(&path).unwrap_or_else(|error| panic!("open {kind}: {error}"));
    let tracks = input.tracks();
    assert_eq!(
        tracks.len(),
        1,
        "{kind}: expected exactly 1 track, got {tracks:?}"
    );
    assert_eq!(tracks[0].kind, TrackKind::Video, "{kind}: track kind");
}

#[test]
fn start_video_writes_mp4_with_only_one_video_track() {
    write_and_verify_video_only(OutputKind::Mp4);
}

#[test]
fn start_video_writes_mkv_with_only_one_video_track() {
    write_and_verify_video_only(OutputKind::Mkv);
}
