import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from whisper_ctranslate2.whisper_ctranslate2 import main


class TestOutputPaths(unittest.TestCase):
    def test_output_paths_use_each_files_language_when_enabled(self):
        for task, flag, expected in (
            ("transcribe", [], {"first.srt", "second.srt"}),
            (
                "transcribe",
                ["--language_suffix", "True"],
                {"first.ca.srt", "second.es.srt"},
            ),
            (
                "translate",
                ["--language_suffix", "True"],
                {"first.en.srt", "second.en.srt"},
            ),
        ):
            with self.subTest(task=task, flag=flag), TemporaryDirectory() as folder:
                argv = [
                    "whisper-ctranslate2",
                    "first.wav",
                    "second.wav",
                    "--output_dir",
                    folder,
                    "--output_format",
                    "srt",
                    "--task",
                    task,
                    *flag,
                ]
                transcript = {
                    "text": "A sample.",
                    "segments": [
                        {"start": 0, "end": 1, "text": "A sample.", "words": []}
                    ],
                }
                with (
                    patch.object(sys, "argv", argv),
                    patch(
                        "whisper_ctranslate2.whisper_ctranslate2.Transcribe"
                    ) as model,
                ):
                    model.return_value.inference.side_effect = [
                        dict(transcript, language="ca"),
                        dict(transcript, language="es"),
                    ]
                    main()
                self.assertEqual(
                    {path.name for path in Path(folder).iterdir()}, expected
                )
