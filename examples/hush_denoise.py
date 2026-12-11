"""Denoise an audio file with Hush and optionally trim quiet pauses."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np

from deepfilternet_rs import Hush


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Audio file that FFmpeg can decode.")
    parser.add_argument("output", type=Path, help="Output WAV file.")
    parser.add_argument(
        "--trim-silence",
        action="store_true",
        help="Shorten quiet pauses (below -45 dBFS) to roughly 0.4 s.",
    )
    args = parser.parse_args()

    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        parser.error("FFmpeg must be installed and available on PATH.")

    model = Hush()
    ffmpeg = [ffmpeg_path, "-loglevel", "error", "-nostdin"]
    pcm_format = ["-f", "f32le", "-ac", "1", "-ar", str(model.sample_rate)]
    decoded = subprocess.run(
        [*ffmpeg, "-i", str(args.input), "-map", "0:a:0", *pcm_format, "pipe:1"],
        check=True,
        stdout=subprocess.PIPE,
    ).stdout
    audio = np.frombuffer(decoded, dtype="<f4").astype(np.float32, copy=False)

    chunk_size = model.frame_length * 10
    chunks = []
    for start in range(0, audio.size, chunk_size):
        chunks.append(model.push(audio[start : start + chunk_size]))
    chunks.append(model.finish())
    enhanced = np.concatenate(chunks)

    encode = [*ffmpeg, "-n", *pcm_format, "-i", "pipe:0"]
    if args.trim_silence:
        encode += [
            "-af",
            "silenceremove=stop_periods=-1:stop_duration=0.4:stop_threshold=-45dB",
        ]
    subprocess.run(
        [*encode, "-c:a", "pcm_s16le", "-f", "wav", str(args.output.resolve())],
        input=enhanced.astype("<f4", copy=False).tobytes(),
        check=True,
    )


if __name__ == "__main__":
    main()
