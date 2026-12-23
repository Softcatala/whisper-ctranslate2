import json
import os
import unittest
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from unittest.mock import patch

from faster_whisper.transcribe import Segment, Word

from whisper_ctranslate2.whisper_ctranslate2 import main
from whisper_ctranslate2.writers import (
    WriteJSON,
    WriteSRT,
    WriteTSV,
    WriteTXT,
    WriteVTT,
)


class TestWriters(unittest.TestCase):
    def _get_segment(self, text, start=0, end=1):
        return Segment(
            start=start,
            end=end,
            text=text,
            words=[],
            avg_logprob=0,
            no_speech_prob=0,
            id=0,
            seek=0,
            tokens=[],
            temperature=0,
            compression_ratio=0,
        )._asdict()

    def _read_subtitles(self, filename):
        with open(filename, "r") as fh_r:
            return fh_r.readlines()

    def _get_temp_file_name_dir(self):
        f = NamedTemporaryFile()
        return f.name, os.path.dirname(f.name)

    def test_writetext(self):
        segments = [
            self._get_segment("Hello my friends."),
            self._get_segment("How are you?"),
        ]
        results = {"text": "all text", "segments": segments}

        filename, dirname = self._get_temp_file_name_dir()
        subtitlesWriter = WriteTXT(output_dir=dirname)
        subtitlesWriter(results, filename, dict())

        r = self._read_subtitles(filename + ".txt")

        self.assertEqual(2, len(r), "len")
        self.assertEqual("Hello my friends.\n", r[0], "text")
        self.assertEqual("How are you?\n", r[1], "text")

    def test_writetext_speaker(self):
        segment = self._get_segment("Hello", start=1, end=4)
        segment["speaker"] = "John"
        segments = [segment]
        results = {"text": "all text", "segments": segments}

        filename, dirname = self._get_temp_file_name_dir()
        subtitlesWriter = WriteTXT(output_dir=dirname)
        subtitlesWriter(results, filename, dict())

        r = self._read_subtitles(filename + ".txt")

        self.assertEqual(1, len(r), "len")
        self.assertEqual("[John]: Hello\n", r[0], "text")

    def test_write_srt(self):
        segments = [
            self._get_segment("Hello my friends.", start=1, end=5),
            self._get_segment("How are you?", start=6.5, end=8),
        ]
        results = {"text": "all text", "segments": segments}

        filename, dirname = self._get_temp_file_name_dir()
        subtitlesWriter = WriteSRT(output_dir=dirname)
        subtitlesWriter(results, filename, {})
        r = self._read_subtitles(filename + ".srt")

        self.assertEqual(8, len(r), "text")
        self.assertEqual("1\n", r[0], "text")
        self.assertEqual("00:00:01,000 --> 00:00:05,000\n", r[1], "text")
        self.assertEqual("Hello my friends.\n", r[2], "text")
        self.assertEqual("\n", r[3], "text")
        self.assertEqual("2\n", r[4], "text")
        self.assertEqual("00:00:06,500 --> 00:00:08,000\n", r[5], "text")
        self.assertEqual("How are you?\n", r[6], "text")
        self.assertEqual("\n", r[7], "text")

    def test_write_srt_preserves_segment_without_word_timestamps(self):
        segments = [
            self._get_segment("Hello", start=0, end=1),
            self._get_segment("How are you?", start=1, end=2),
            self._get_segment("Goodbye", start=2, end=3),
        ]
        segments[0]["words"] = [
            Word(start=0, end=1, word="Hello", probability=1)._asdict(),
        ]
        segments[2]["words"] = [
            Word(start=2, end=3, word="Goodbye", probability=1)._asdict(),
        ]
        results = {"text": "Hello How are you? Goodbye", "segments": segments}

        subtitles = list(WriteSRT(output_dir=".").iterate_result(results, {}))

        self.assertEqual(
            [
                ("00:00:00,000", "00:00:01,000", "Hello"),
                ("00:00:01,000", "00:00:02,000", "How are you?"),
                ("00:00:02,000", "00:00:03,000", "Goodbye"),
            ],
            subtitles,
        )

    def test_write_tsv(self):
        segments = [
            self._get_segment("Hello my friends.", start=1, end=5),
            self._get_segment("How are you?", start=6.5, end=8),
        ]
        results = {"text": "all text", "segments": segments}

        filename, dirname = self._get_temp_file_name_dir()
        subtitlesWriter = WriteTSV(output_dir=dirname)
        subtitlesWriter(results, filename, {})
        r = self._read_subtitles(filename + ".tsv")
        self.assertEqual(3, len(r), "text")
        self.assertEqual("start\tend\ttext\n", r[0], "text")
        self.assertEqual("1000\t5000\tHello my friends.\n", r[1], "text")
        self.assertEqual("6500\t8000\tHow are you?\n", r[2], "text")

    def test_write_vtt(self):
        segments = [
            self._get_segment("Hello my friends.", start=1, end=5),
            self._get_segment("How are you?", start=6.5, end=8),
        ]
        results = {"text": "all text", "segments": segments}

        filename, dirname = self._get_temp_file_name_dir()
        subtitlesWriter = WriteVTT(output_dir=dirname)
        subtitlesWriter(results, filename, {})
        r = self._read_subtitles(filename + ".vtt")
        self.assertEqual(8, len(r), "text")
        self.assertEqual("WEBVTT\n", r[0], "text")
        self.assertEqual("\n", r[1], "text")
        self.assertEqual("00:01.000 --> 00:05.000\n", r[2], "text")
        self.assertEqual("Hello my friends.\n", r[3], "text")
        self.assertEqual("\n", r[4], "text")
        self.assertEqual("00:06.500 --> 00:08.000\n", r[5], "text")
        self.assertEqual("How are you?\n", r[6], "text")
        self.assertEqual("\n", r[7], "text")

    def test_write_srt_words(self):
        segment = self._get_segment("Hello", start=1, end=5)
        segments = [segment]
        segments[0]["words"] = [
            Word(start=1, end=2, word="Hello", probability=0)._asdict(),
        ]

        results = {"text": "all text", "segments": segments}

        filename, dirname = self._get_temp_file_name_dir()
        subtitlesWriter = WriteSRT(output_dir=dirname)
        subtitlesWriter(results, filename, {"highlight_words": True})
        r = self._read_subtitles(filename + ".srt")

        self.assertEqual(4, len(r), "text")
        self.assertEqual("1\n", r[0], "text")
        self.assertEqual("00:00:01,000 --> 00:00:02,000\n", r[1], "text")
        self.assertEqual("<u>Hello</u>\n", r[2], "text")

    def test_write_srt_words_speaker(self):
        segment = self._get_segment("Hello", start=1, end=5)
        segment["speaker"] = "John"
        segments = [segment]
        results = {"text": "all text", "segments": segments}

        filename, dirname = self._get_temp_file_name_dir()
        subtitlesWriter = WriteSRT(output_dir=dirname)
        subtitlesWriter(results, filename, {"highlight_words": True})
        r = self._read_subtitles(filename + ".srt")

        self.assertEqual(4, len(r), "text")
        self.assertEqual("1\n", r[0], "text")
        self.assertEqual("00:00:01,000 --> 00:00:05,000\n", r[1], "text")
        self.assertEqual("[John]: Hello\n", r[2], "text")

    def test_write_srt_words_max_line_width(self):
        segment = self._get_segment("Hello friends", start=1, end=5)
        segments = [segment]
        segments[0]["words"] = [
            Word(start=1, end=2, word="Hello", probability=0)._asdict(),
            Word(start=4, end=6, word="friends", probability=0)._asdict(),
        ]

        results = {"text": "all text", "segments": segments}

        filename, dirname = self._get_temp_file_name_dir()
        subtitlesWriter = WriteSRT(output_dir=dirname)
        subtitlesWriter(results, filename, {"max_line_width": 5})
        r = self._read_subtitles(filename + ".srt")
        self.assertEqual(5, len(r), "text")
        self.assertEqual("1\n", r[0], "text")
        self.assertEqual("00:00:01,000 --> 00:00:06,000\n", r[1], "text")
        self.assertEqual("Hello\n", r[2], "text")
        self.assertEqual("friends\n", r[3], "text")
        self.assertEqual("\n", r[4], "text")

    def test_line_width_takes_precedence_over_word_count(self):
        segment = self._get_segment("Hello world", end=2)
        segment["words"] = [
            {"start": 0, "end": 1, "word": "Hello"},
            {"start": 1, "end": 2, "word": " world"},
        ]
        with (
            TemporaryDirectory() as directory,
            patch("whisper_ctranslate2.whisper_ctranslate2.Transcribe") as transcribe,
        ):
            transcribe.return_value.inference.return_value = {"segments": [segment]}
            for fmt in ("srt", "vtt"):
                args = [
                    "whisper-ctranslate2",
                    "sample.wav",
                    "--word_timestamps",
                    "True",
                    "--output_dir",
                    directory,
                    "--output_format",
                    fmt,
                    "--max_line_width",
                    "40",
                    "--max_words_per_line",
                    "1",
                ]
                with self.subTest(fmt=fmt), patch("sys.argv", args):
                    with self.assertWarnsRegex(
                        UserWarning, "max_words_per_line has no effect"
                    ):
                        main()
                    cues = Path(directory, f"sample.{fmt}").read_text()
                    self.assertIn("Hello world", cues)
                    self.assertEqual(cues.count("-->"), 1)

    def test_write_srt_max_words_per_line(self):
        segment = self._get_segment("Hello friends", start=1, end=5)
        segments = [segment]
        segments[0]["words"] = [
            Word(start=1, end=2, word="Hello", probability=0)._asdict(),
            Word(start=4, end=6, word=" all", probability=0)._asdict(),
            Word(start=7, end=9, word=" my", probability=0)._asdict(),
            Word(start=10, end=15, word=" friends", probability=0)._asdict(),
            Word(start=16, end=17, word=" here", probability=0)._asdict(),
        ]

        results = {"text": "all text", "segments": segments}

        filename, dirname = self._get_temp_file_name_dir()
        subtitlesWriter = WriteSRT(output_dir=dirname)
        subtitlesWriter(results, filename, {"max_words_per_line": 2})
        r = self._read_subtitles(filename + ".srt")
        self.assertEqual(12, len(r), "text")
        self.assertEqual("1\n", r[0], "text")
        self.assertEqual("00:00:01,000 --> 00:00:06,000\n", r[1], "text")
        self.assertEqual("Hello all\n", r[2], "text")
        self.assertEqual("\n", r[3], "text")
        self.assertEqual("2\n", r[4], "text")
        self.assertEqual("00:00:07,000 --> 00:00:15,000\n", r[5], "text")
        self.assertEqual("my friends\n", r[6], "text")
        self.assertEqual("\n", r[7], "text")
        self.assertEqual("00:00:16,000 --> 00:00:17,000\n", r[9], "text")
        self.assertEqual("here\n", r[10], "text")
        self.assertEqual("\n", r[11], "text")

    def test_write_srt_words_max_line_count(self):
        segment = self._get_segment("Hello friends", start=1, end=5)
        segments = [segment]
        segments[0]["words"] = [
            Word(start=1, end=2, word="Hello", probability=0)._asdict(),
            Word(start=4, end=6, word="friends", probability=0)._asdict(),
        ]

        results = {"text": "all text", "segments": segments}

        filename, dirname = self._get_temp_file_name_dir()
        subtitlesWriter = WriteSRT(output_dir=dirname)
        subtitlesWriter(results, filename, {"max_line_width": 5, "max_line_count": 1})
        r = self._read_subtitles(filename + ".srt")
        self.assertEqual(8, len(r), "text")
        self.assertEqual("1\n", r[0], "text")
        self.assertEqual("00:00:01,000 --> 00:00:02,000\n", r[1], "text")
        self.assertEqual("Hello\n", r[2], "text")
        self.assertEqual("\n", r[3], "text")
        self.assertEqual("2\n", r[4], "text")
        self.assertEqual("00:00:04,000 --> 00:00:06,000\n", r[5], "text")
        self.assertEqual("friends\n", r[6], "text")
        self.assertEqual("\n", r[7], "text")

    def test_write_json(self):
        segment = self._get_segment("Hello", start=0, end=0)
        segments = [segment]

        results = {"text": "all text", "segments": segments}

        filename, dirname = self._get_temp_file_name_dir()
        subtitlesWriter = WriteJSON(output_dir=dirname)
        subtitlesWriter(results, filename, {"highlight_words": True})

        with open(filename + ".json") as json_file:
            json_data = json.load(json_file)

        self.assertEqual("all text", json_data["text"])
        self.assertEqual(1, len(json_data["segments"]))
        self.assertEqual(0, len(json_data["segments"][0]["words"]))

    def test_write_words_json(self):
        WORD_START = 1
        WORD_END = 5
        WORD = "Hello"
        segment = self._get_segment("Hello", start=0, end=0)
        segments = [segment]
        segments[0]["words"] = [
            Word(start=WORD_START, end=WORD_END, word=WORD, probability=0)._asdict(),
        ]

        results = {"text": "all text", "segments": segments}

        filename, dirname = self._get_temp_file_name_dir()
        subtitlesWriter = WriteJSON(output_dir=dirname)
        subtitlesWriter(results, filename, {"highlight_words": True})

        with open(filename + ".json") as json_file:
            json_data = json.load(json_file)

        self.assertEqual("all text", json_data["text"])
        self.assertEqual(1, len(json_data["segments"]))
        self.assertEqual(1, len(json_data["segments"][0]["words"]))

        word_dict = json_data["segments"][0]["words"][0]
        self.assertEqual(WORD, word_dict["word"])
        self.assertEqual(WORD_START, word_dict["start"])
        self.assertEqual(WORD_END, word_dict["end"])


if __name__ == "__main__":
    unittest.main()
