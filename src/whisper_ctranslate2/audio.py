"""Audio track selection.

faster-whisper decodes the first audio track of a file, which is not always
the one you want: dual audio releases usually carry the original track first
and a dub second. These helpers let the CLI list the audio tracks of a file
and decode a specific one.
"""

from typing import List, NamedTuple

import av
import numpy as np


class AudioTrack(NamedTuple):
    index: int
    codec: str
    channels: int
    sample_rate: int
    language: str
    title: str


def list_audio_tracks(audio_path: str) -> List[AudioTrack]:
    """Return the audio tracks of a media file, in decode order."""
    tracks = []

    with av.open(audio_path, mode="r", metadata_errors="ignore") as container:
        for index, stream in enumerate(container.streams.audio):
            metadata = stream.metadata or {}
            tracks.append(
                AudioTrack(
                    index=index,
                    codec=stream.codec_context.name,
                    channels=stream.codec_context.channels,
                    sample_rate=stream.codec_context.sample_rate,
                    language=metadata.get("language", ""),
                    title=metadata.get("title", ""),
                )
            )

    return tracks


def decode_audio_track(
    audio_path: str, track: int = 0, sampling_rate: int = 16000
) -> np.ndarray:
    """Decode one audio track of a media file to mono float32 samples.

    This mirrors ``faster_whisper.audio.decode_audio``, but decodes the track
    at ``track`` instead of always the first one.

    Args:
      audio_path: Path to the input file.
      track: Index of the audio track to decode, counted from 0 in decode order.
      sampling_rate: Resample the audio to this sample rate.

    Returns:
      A float32 Numpy array.
    """
    if track < 0:
        raise ValueError(f"Invalid audio track: {track}")

    resampler = av.audio.resampler.AudioResampler(
        format="s16",
        layout="mono",
        rate=sampling_rate,
    )

    chunks = []

    with av.open(audio_path, mode="r", metadata_errors="ignore") as container:
        n_tracks = len(container.streams.audio)

        if track >= n_tracks:
            raise ValueError(
                f"Invalid audio track: {track}. '{audio_path}' has {n_tracks} audio track(s)."
            )

        for frame in container.decode(audio=track):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))

        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))

    if not chunks:
        return np.zeros(0, dtype=np.float32)

    # Convert s16 back to f32.
    return np.concatenate(chunks).astype(np.float32) / 32768.0
