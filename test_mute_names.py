import io
from pathlib import Path
import tempfile
import unittest
import wave

from mute_names import choose, export


class Review(unittest.TestCase):
    def test_homophone(self):
        words = [("王", 1.62, 1.78), ("小", 1.78, 2.04), ("琳", 2.04, 2.30)]
        left, right = choose("1-3", words, 6.96, .15)[0]
        self.assertAlmostEqual(left, 1.47)
        self.assertAlmostEqual(right, 2.45)

    def test_manual_ranges_and_word_ids(self):
        words = [("a", 0, .25), ("b", .3, .5), ("c", .93, 1)]
        first, second = choose("3 1 0.25:0.32 2", words, 1, .1)
        self.assertEqual(first, (0, .6))
        self.assertAlmostEqual(second[0], .83)
        self.assertEqual(second[1], 1)

    def test_cancel(self):
        self.assertEqual(choose("  ", [], 1, 0), [])

    def test_invalid_selection(self):
        for item in ("1", "0", "-1:1", "1:0", "0:1.01", "1:1", "3-1", "nan:1", "0:0.1 bad"):
            with self.subTest(item=item), self.assertRaises(ValueError):
                choose(item, [], 1, 0)

    def test_pcm(self):
        for channels in (1, 2):
            with self.subTest(channels=channels), tempfile.TemporaryDirectory() as folder:
                raw = io.BytesIO()
                frame = b"\x55\x10" * channels
                with wave.open(raw, "wb") as w:
                    w.setparams((channels, 2, 16000, 0, "NONE", "not compressed"))
                    w.writeframes(frame * 32000)
                raw.seek(0)
                dst = Path(folder) / "copy.wav"
                with wave.open(raw, "rb") as src:
                    # This span crosses a 16,384-frame read boundary.
                    export(src, dst, [(1, 1.25)])
                    with self.assertRaises(FileExistsError):
                        export(src, dst, [(0, 1)])
                    with wave.open(str(dst), "rb") as result:
                        self.assertEqual(result.getparams(), src.getparams())
                        self.assertEqual(result.readframes(32000),
                                         frame*16000 + bytes(len(frame)*4000) + frame*12000)


if __name__ == "__main__":
    unittest.main()
