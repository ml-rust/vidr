//! Video-only outputs started through [`OutputMux::start_video`], with no
//! source file.

use containr::TrackKind;
use vidr::Rational;
use vidr::encode::{EncodeCodec, EncodedPacket};
use vidr::media::{Chapter, ChapterSource, Input, OutputKind, OutputMux, VideoOutput};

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

fn write_and_verify_chapters(kind: OutputKind) {
    let time_base = Rational::new(1, 1000).unwrap();
    let video = VideoOutput::new(EncodeCodec::H264, AVCC.to_vec(), 320, 240, time_base);
    let path = scratch_path("video_chapters", kind.extension(), kind.extension());

    let chapters = vec![
        Chapter {
            start: 0,
            duration: Some(1_500),
            timescale: 1_000,
            title: "Open Sketch".to_owned(),
            source: ChapterSource::Chpl,
        },
        Chapter {
            start: 1_500,
            duration: Some(2_000),
            timescale: 1_000,
            title: "Extrude Boss".to_owned(),
            source: ChapterSource::Chpl,
        },
    ];

    let mut mux =
        OutputMux::start_video_with_facts(create(&path), kind, video, Vec::new(), chapters.clone())
            .unwrap_or_else(|error| panic!("start_video_with_facts {kind}: {error}"));

    let packets = [
        EncodedPacket {
            data: vec![0x00, 0x00, 0x00, 0x02, 0x65, 0x88],
            pts: 0,
            dts: 0,
            duration: 1_500,
            keyframe: true,
        },
        EncodedPacket {
            data: vec![0x00, 0x00, 0x00, 0x02, 0x41, 0x9a],
            pts: 1_500,
            dts: 1_500,
            duration: 2_000,
            keyframe: false,
        },
    ];
    for packet in &packets {
        mux.write_video(packet)
            .unwrap_or_else(|error| panic!("write_video {kind}: {error}"));
    }
    mux.finish()
        .unwrap_or_else(|error| panic!("finish {kind}: {error}"));

    let input = Input::open(&path).unwrap_or_else(|error| panic!("open {kind}: {error}"));
    let read_chapters = match &input {
        #[cfg(feature = "mp4")]
        Input::Mp4 { demuxer, .. } => demuxer.chapters(),
        #[cfg(feature = "mkv")]
        Input::Mkv { demuxer, .. } => demuxer.chapters(),
        _ => panic!("unexpected input variant for {kind}"),
    };
    match kind {
        OutputKind::Mp4 => {
            let chpl: Vec<&str> = read_chapters
                .iter()
                .filter(|chapter| matches!(chapter.source, ChapterSource::Chpl))
                .map(|chapter| chapter.title.as_str())
                .collect();
            let track: Vec<&str> = read_chapters
                .iter()
                .filter(|chapter| matches!(chapter.source, ChapterSource::Track(_)))
                .map(|chapter| chapter.title.as_str())
                .collect();
            assert_eq!(
                chpl,
                ["Open Sketch", "Extrude Boss"],
                "{kind}: chpl chapters"
            );
            assert_eq!(
                track,
                ["Open Sketch", "Extrude Boss"],
                "{kind}: track chapters"
            );
        }
        OutputKind::Mkv => {
            let titles: Vec<&str> = read_chapters
                .iter()
                .map(|chapter| chapter.title.as_str())
                .collect();
            assert_eq!(titles, ["Open Sketch", "Extrude Boss"], "{kind}: chapters");
        }
    }
}

#[test]
fn start_video_with_facts_round_trips_chapters_in_mp4_and_mkv() {
    write_and_verify_chapters(OutputKind::Mp4);
    write_and_verify_chapters(OutputKind::Mkv);
}

#[test]
fn start_video_with_facts_refuses_non_increasing_chapter_timestamps() {
    let time_base = Rational::new(1, 1000).unwrap();
    let video = VideoOutput::new(EncodeCodec::H264, AVCC.to_vec(), 320, 240, time_base);
    let bad_chapters = vec![
        Chapter {
            start: 1_000,
            duration: None,
            timescale: 1_000,
            title: "First".to_owned(),
            source: ChapterSource::Chpl,
        },
        Chapter {
            start: 1_000,
            duration: None,
            timescale: 1_000,
            title: "Duplicate".to_owned(),
            source: ChapterSource::Chpl,
        },
    ];
    for kind in [OutputKind::Mp4, OutputKind::Mkv] {
        let buf = std::io::Cursor::new(Vec::new());
        let res = OutputMux::start_video_with_facts(
            buf,
            kind,
            video.clone(),
            Vec::new(),
            bad_chapters.clone(),
        );
        assert!(
            res.is_err(),
            "{kind}: expected refusal on non-increasing chapter starts"
        );
    }
}
