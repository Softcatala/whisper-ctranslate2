import os
import shutil
import subprocess
import unittest
from tempfile import NamedTemporaryFile

import numpy as np

from whisper_ctranslate2.audio import decode_audio_track, list_audio_tracks

SAMPLING_RATE = 16000
N_SAMPLES = 16000


FFMPEG = shutil.which("ffmpeg")


def _dominant_frequency(audio, sampling_rate=SAMPLING_RATE):
    spectrum = np.abs(np.fft.rfft(audio))
    return float(np.argmax(spectrum) * sampling_rate / len(audio))


def _write_two_track_file(path):
    """Write a file whose two audio tracks carry different tones."""
    subprocess.run(
        [
            FFMPEG,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate={SAMPLING_RATE}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=880:sample_rate={SAMPLING_RATE}",
            "-t",
            "1",
            "-map",
            "0:a",
            "-map",
            "1:a",
            "-c:a",
            "aac",
            path,
        ],
        check=True,
    )


@unittest.skipUnless(FFMPEG, "ffmpeg is required to build the test fixture")
class TestAudioTracks(unittest.TestCase):
    def setUp(self):
        self.file = NamedTemporaryFile(suffix=".mp4", delete=False)
        self.file.close()
        _write_two_track_file(self.file.name)

    def tearDown(self):
        os.unlink(self.file.name)

    def test_list_audio_tracks(self):
        tracks = list_audio_tracks(self.file.name)

        self.assertEqual(len(tracks), 2)
        self.assertEqual([track.index for track in tracks], [0, 1])
        for track in tracks:
            self.assertEqual(track.channels, 1)
            self.assertEqual(track.sample_rate, SAMPLING_RATE)

    def test_decode_first_track(self):
        audio = decode_audio_track(self.file.name, 0)

        self.assertEqual(audio.dtype, np.float32)
        self.assertAlmostEqual(len(audio), N_SAMPLES, delta=SAMPLING_RATE // 10)
        self.assertAlmostEqual(_dominant_frequency(audio), 440, delta=5)

    def test_decode_second_track(self):
        audio = decode_audio_track(self.file.name, 1)

        self.assertEqual(audio.dtype, np.float32)
        self.assertAlmostEqual(len(audio), N_SAMPLES, delta=SAMPLING_RATE // 10)
        self.assertAlmostEqual(_dominant_frequency(audio), 880, delta=5)

    def test_tracks_are_not_the_same(self):
        first = decode_audio_track(self.file.name, 0)
        second = decode_audio_track(self.file.name, 1)

        self.assertFalse(np.allclose(first, second))

    def test_defaults_to_first_track(self):
        np.testing.assert_allclose(
            decode_audio_track(self.file.name), decode_audio_track(self.file.name, 0)
        )

    def test_invalid_track_raises(self):
        with self.assertRaises(ValueError) as context:
            decode_audio_track(self.file.name, 2)

        self.assertIn("has 2 audio track(s)", str(context.exception))

        with self.assertRaises(ValueError):
            decode_audio_track(self.file.name, -1)


if __name__ == "__main__":
    unittest.main()
