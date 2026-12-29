"""Review a transcript locally and mute selected words or time ranges in a WAV."""
import argparse
import math
import os
from pathlib import Path
import re
import wave


def choose(selection, words, duration, pad):
    """1-based inclusive word IDs or explicit seconds. Pad once, then merge."""
    intervals = []
    for token in selection.split():
        if re.fullmatch(r"[0-9]+(-[0-9]+)?", token):
            ids = [int(i) for i in token.split("-")]
            if not 1 <= ids[0] <= ids[-1] <= len(words):
                raise ValueError("Unknown word or reversed range")
            start, end = words[ids[0]-1][1], words[ids[-1]-1][2]
        elif re.fullmatch(r"[0-9]+(?:\.[0-9]+)?:[0-9]+(?:\.[0-9]+)?", token):
            start, end = map(float, token.split(":"))
        else:
            raise ValueError("Enter word IDs like 3-5 or seconds like 0.5:1.2")
        if not 0 <= start < end <= duration:
            raise ValueError("Check the times. Use a manual range inside the recording.")
        intervals.append((max(0, start-pad), min(duration, end+pad)))

    merged = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def export(src, dst, intervals):
    """Copy just PCM frames to a new WAV. Do not copy optional metadata chunks."""
    if not intervals:
        raise ValueError("No selections")
    rate = src.getframerate()
    width = src.getnchannels() * src.getsampwidth()
    spans = [(math.floor(a*rate), math.ceil(b*rate)) for a, b in intervals]
    with os.fdopen(os.open(dst, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as raw:
        with wave.open(raw, "wb") as out:
            out.setparams(src.getparams())
            pos = 0
            while pos < src.getnframes():
                data = bytearray(src.readframes(16384))
                if not data or len(data) % width:
                    raise ValueError("Truncated input. Discard the partial copy.")
                stop = pos + len(data) // width
                for start, end in spans:
                    i, j = max(pos, start) - pos, min(stop, end) - pos
                    if j > i:
                        data[i*width:j*width] = bytes((j-i)*width)
                out.writeframesraw(data)
                pos = stop


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--language", choices=["en", "zh"], required=True)
    p.add_argument("--model", default="small", help="Locally cached model name or directory")
    p.add_argument("--pad-ms", type=int, default=150)
    p.add_argument("--manual", action="store_true", help="Skip speech recognition")
    args = p.parse_args()
    if not 0 <= args.pad_ms <= 5000:
        p.error("Choose padding between 0 and 5000 milliseconds")
    if args.output.exists():
        p.error("Choose a new output file")
    with wave.open(str(args.source), "rb") as src:
        if src.getsampwidth() != 2 or src.getnchannels() not in (1, 2):
            p.error("Use a 16-bit mono or stereo PCM WAV")
        duration = src.getnframes() / src.getframerate()
        print(f"Length {duration:.3f} s. Private transcript will appear in this terminal.")
        words = []
        if not args.manual:
            from faster_whisper import WhisperModel
            model = WhisperModel(args.model, device="cpu", compute_type="int8",
                                 cpu_threads=2, local_files_only=True)
            # Read only the open PCM stream. The model accepts mono 16 kHz floats.
            import numpy as np
            import av
            src.rewind()
            resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
            audio = []
            while chunk := src.readframes(16384):
                samples = np.frombuffer(chunk, dtype="<i2").reshape(-1, src.getnchannels())
                mono = samples.mean(axis=1, dtype=np.float32) / 32768
                frame = av.AudioFrame.from_ndarray(mono[None, :], format="flt", layout="mono")
                frame.sample_rate = src.getframerate()
                audio.extend(out.to_ndarray().ravel() for out in resampler.resample(frame))
            audio.extend(out.to_ndarray().ravel() for out in resampler.resample(None))
            if not audio:
                p.error("No audio frames")
            segments, _ = model.transcribe(np.concatenate(audio), word_timestamps=True,
                                           language=args.language, beam_size=3)
            for s in segments:
                for w in s.words or ():
                    words.append((w.word, w.start, w.end))
                    print(f"{len(words):4}  {w.start:7.2f}–{w.end:7.2f}  {w.word.strip()}")
            src.rewind()
        print("Listen to your original. Select by word ID (4-6 9) or seconds (0.3:1.7).")
        print("Press Enter with no selection to cancel.")
        while True:
            try:
                intervals = choose(input("Mute > "), words, duration, args.pad_ms / 1000)
            except ValueError as err:
                print(err)
                continue
            if not intervals:
                return
            print("Mute on all channels", " ".join(f"[{a:.3f}, {b:.3f}]" for a, b in intervals))
            response = input("Type WRITE to export or press Enter to reselect > ")
            if response == "WRITE":
                export(src, args.output, intervals)
                print("Listen to the whole copy before sharing. Check names, voices and context.")
                return


if __name__ == "__main__":
    main()
