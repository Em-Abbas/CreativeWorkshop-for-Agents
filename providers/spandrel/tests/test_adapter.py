"""Runs inside the spandrel environment: python -I providers/spandrel/tests/test_adapter.py"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(HERE, "..", "src", "adapter.py")
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TEXT = os.path.join(ROOT, "conformance", "fixtures", "image", "text-sample.png")
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import adapter  # noqa: E402


def psnr(a, b):
    return 10 * np.log10(1 / np.mean((np.asarray(a, dtype=np.float64) / 255 - np.asarray(b, dtype=np.float64) / 255) ** 2))


class SpandrelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True, text=True,
                             encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def upscale(self, path, **settings):
        return self.call({"method": "invoke", "params": {
            "capability": "image.enhance.upscale@1", "settings": settings,
            "inputs": {"image": {"path": path}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]

    def erase(self, path, **settings):
        return self.call({"method": "invoke", "params": {
            "capability": "image.restore.remove-object@1", "settings": settings,
            "inputs": {"image": {"path": path}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]

    def erased(self, path, **settings):
        result = self.erase(path, **settings)["result"]["outputs"]["image"]
        with Image.open(result["path"]) as picture:
            picture.load()
        return picture, result

    def save(self, name, image, **options):
        path = os.path.join(self.tmp, name)
        image.save(path, **options)
        return path

    def test_describes_both_utilities(self):
        reply = self.call({"method": "describe"})[0]["result"]
        self.assertEqual(reply["bindings"], ["image.enhance.upscale@1", "image.restore.remove-object@1"])

    def test_adds_detail_an_ordinary_resize_cannot(self):
        # Shrink a piece of text to a quarter, then bring it back: the AI must land much closer to the original.
        original = Image.open(TEXT).convert("RGB").crop((0, 0, 192, 120))
        small = self.save("small.png", original.resize((48, 30), Image.Resampling.BOX))
        result = self.upscale(small)["result"]["outputs"]["image"]
        self.assertEqual((result["props"]["width"], result["props"]["height"], result["format"]), (192, 120, "png"))
        with Image.open(result["path"]) as upscaled:
            ai = psnr(upscaled.convert("RGB"), original)
        plain = psnr(Image.open(small).resize((192, 120), Image.Resampling.LANCZOS), original)
        self.assertGreater(ai, plain + 3, f"AI {ai:.1f} dB, ordinary resize {plain:.1f} dB")

    def test_scale_two_and_three_give_exact_sizes(self):
        path = self.save("photo.png", Image.open(TEXT).convert("RGB").crop((0, 0, 30, 20)))
        for scale in (2, 3):
            with self.subTest(scale=scale):
                props = self.upscale(path, scale=scale)["result"]["outputs"]["image"]["props"]
                self.assertEqual((props["width"], props["height"], props["scale"]), (30 * scale, 20 * scale, scale))

    def test_tiles_join_without_seams(self):
        rng = np.random.default_rng(7)
        picture = np.asarray(Image.open(TEXT).convert("RGB").crop((0, 0, 96, 64)), dtype=np.float32) / 255
        picture = np.clip(picture + rng.normal(0, 0.02, picture.shape).astype(np.float32), 0, 1)
        whole = adapter._upscale(picture, tile=10_000)
        tiled = adapter._upscale(picture, tile=40, pad=24)   # 3 x 2 tiles
        self.assertEqual(tiled.shape, (256, 384, 3))
        self.assertLess(float(np.abs(tiled - whole).mean()) * 255, 1.0)

    def test_transparency_keys_become_alpha(self):
        for mode, key in (("RGB", (65, 123, 200)), ("L", 57)):
            with self.subTest(mode=mode):
                original = Image.new(mode, (6, 4), key)
                original.putpixel((0, 0), 0 if mode == "L" else (0, 0, 0))
                path = self.save(mode + ".png", original, transparency=key)
                with Image.open(path) as image:
                    _, alpha, output_mode = adapter._layers(image)
                self.assertEqual(output_mode, mode + "A")
                self.assertEqual(float(alpha[0, 0]), 1)
                self.assertEqual(float(alpha[1, 1]), 0)

    def test_sixteen_bit_overshoot_is_clipped(self):
        pixels = np.array([[[-0.02] * 3, [1.02] * 3]], dtype=np.float32)
        gray = adapter._assemble(pixels, None, "I;16")
        self.assertEqual(list(gray.get_flattened_data()), [0, 65535])

    def test_keeps_transparency(self):
        image = Image.new("RGBA", (24, 16), (200, 40, 40, 255))
        image.paste((0, 0, 0, 0), (0, 0, 12, 16))
        result = self.upscale(self.save("half.png", image), scale=2)["result"]["outputs"]["image"]
        with Image.open(result["path"]) as upscaled:
            self.assertEqual(upscaled.mode, "RGBA")
            alpha = np.asarray(upscaled.getchannel("A"))
        self.assertEqual(int(alpha[:, :20].max()), 0)
        self.assertEqual(int(alpha[:, 28:].min()), 255)

    def test_keeps_gray_and_16_bit_gray(self):
        gray = self.save("gray.png", Image.open(TEXT).convert("L").crop((0, 0, 20, 12)))
        deep = self.save("deep.png", Image.fromarray(np.tile(np.linspace(0, 65535, 20), (12, 1)).astype(np.uint16)))
        for path, mode in ((gray, "L"), (deep, "I;16")):
            with self.subTest(mode=mode):
                result = self.upscale(path, scale=2)["result"]["outputs"]["image"]
                with Image.open(result["path"]) as upscaled:
                    self.assertEqual((upscaled.mode, upscaled.size), (mode, (40, 24)))
                    if mode == "I;16":
                        self.assertGreater(int(np.asarray(upscaled).max()), 60000)

    def test_keeps_the_file_type_and_turns_by_the_camera_orientation(self):
        photo = Image.open(TEXT).convert("RGB").crop((0, 0, 20, 10))
        exif = Image.Exif()
        exif[0x0112] = 6  # stored sideways; viewers turn it upright
        jpeg = self.save("photo.jpg", photo, exif=exif, quality=95)
        webp = self.save("photo.webp", photo, lossless=True)
        result = self.upscale(jpeg, scale=2)["result"]["outputs"]["image"]
        self.assertEqual((result["format"], result["props"]["width"], result["props"]["height"]), ("jpg", 20, 40))
        with Image.open(result["path"]) as upscaled:
            self.assertEqual(upscaled.format, "JPEG")
            self.assertNotEqual(upscaled.getexif().get(0x0112), 6)
        self.assertEqual(self.upscale(webp, scale=2)["result"]["outputs"]["image"]["format"], "webp")

    def test_the_same_picture_gives_the_same_file(self):
        path = self.save("photo.png", Image.open(TEXT).convert("RGB").crop((40, 20, 72, 44)))
        files = []
        for _ in range(2):
            with open(self.upscale(path)["result"]["outputs"]["image"]["path"], "rb") as f:
                files.append(f.read())
        self.assertEqual(files[0], files[1])

    def test_refuses_animations_and_pictures_too_big_to_make(self):
        frames = [Image.new("RGB", (8, 8), colour) for colour in ("red", "blue")]
        gif = os.path.join(self.tmp, "anim.gif")
        frames[0].save(gif, save_all=True, append_images=frames[1:])
        huge = self.save("huge.png", Image.new("L", (5000, 4000)))
        for path, words, hint in ((gif, "animation with 2 frames", "image.animated.extract-frames"),
                                  (huge, "20000x16000", "smaller scale")):
            with self.subTest(path=os.path.basename(path)):
                error = self.upscale(path)["error"]["data"]
                self.assertEqual(error["code"], "input.unsupported")
                self.assertIn(words, error["message"])
                self.assertIn(hint, error["fix"])


    # Erasing objects with LaMa

    def stripes(self, size=256):
        rows = np.arange(size)[:, None].repeat(size, axis=1)
        wave = (128 + 90 * np.sin(2 * np.pi * rows / 16)).astype(np.uint8)
        return np.stack([wave, wave // 2 + 60, 255 - wave], axis=2)

    def test_erases_an_object_and_continues_the_pattern_behind_it(self):
        # A red disk over stripes: the stripes it hid must come back, which no plain fill or blur can do.
        clean = self.stripes()
        scene = Image.fromarray(clean.copy())
        ImageDraw.Draw(scene).ellipse([98, 98, 158, 158], fill=(230, 20, 20))
        picture, result = self.erased(self.save("disk.png", scene), box="90,90 166,166", margin=0)
        out = np.asarray(picture)
        hole = np.zeros(out.shape[:2], dtype=bool)
        hole[90:166, 90:166] = True
        self.assertEqual(result["props"]["areas"], 1)
        self.assertEqual(int((out[..., 0].astype(int) - out[..., 1] > 120)[hole].sum()), 0)   # no red left
        self.assertGreater(np.corrcoef(out[hole][:, 0], clean[hole][:, 0])[0, 1], 0.9)
        mean_fill = np.abs(clean[hole].astype(float) - clean[~hole].mean(axis=0)).mean()
        self.assertLess(np.abs(out[hole].astype(float) - clean[hole]).mean(), mean_fill / 2)
        self.assertTrue(np.array_equal(out[~hole], clean[~hole]))   # every other pixel exactly as it was

    def test_a_mask_picture_marks_an_exact_shape(self):
        rng = np.random.default_rng(1)
        ramp = np.linspace(40, 200, 320)[None, :, None].repeat(240, axis=0).repeat(3, axis=2)
        clean = np.clip(ramp + rng.normal(0, 6, ramp.shape), 0, 255).astype(np.uint8)
        scene = Image.fromarray(clean.copy())
        ImageDraw.Draw(scene).ellipse([120, 80, 200, 160], fill=(20, 200, 40))
        mask = Image.new("L", (320, 240), 0)
        ImageDraw.Draw(mask).ellipse([116, 76, 204, 164], fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(3))   # a soft mask, like image.segment.subject gives
        picture, _ = self.erased(self.save("ball.png", scene), mask_path=self.save("mask.png", mask), margin=0)
        out, hole = np.asarray(picture), np.asarray(mask) >= 128
        self.assertEqual(int((out[..., 1].astype(int) - out[..., 0] > 100)[hole].sum()), 0)   # no green left
        self.assertLess(np.abs(out[hole].astype(float) - clean[hole]).mean(), 12)
        self.assertTrue(np.array_equal(out[~hole], np.asarray(scene)[~hole]))

    def test_the_margin_grows_the_mark(self):
        scene = Image.fromarray(self.stripes(200))
        picture, result = self.erased(self.save("s.png", scene), box="0.5,0.5 0.6,0.6", margin=0.05)
        changed = np.any(np.asarray(picture) != np.asarray(scene), axis=2)
        ys, xs = np.nonzero(changed)
        self.assertGreaterEqual(ys.min(), 90)    # 100 to 120, grown by 10 pixels: 5% of 200
        self.assertLessEqual(ys.max(), 129)
        self.assertEqual(result["props"]["erased"], round(40 * 40 / (200 * 200), 4))

    def test_marks_far_apart_are_filled_separately_at_full_size(self):
        ramp = np.linspace(30, 220, 3000)[None, :, None].repeat(2000, axis=0).repeat(3, axis=2).astype(np.uint8)
        scene = Image.fromarray(ramp.copy())
        draw = ImageDraw.Draw(scene)
        draw.rectangle([100, 100, 160, 160], fill=(255, 0, 255))
        draw.rectangle([2800, 1800, 2860, 1860], fill=(255, 0, 255))
        picture, result = self.erased(self.save("big.png", scene), box="90,90 170,170; 2790,1790 2870,1870")
        out = np.asarray(picture)
        self.assertEqual((result["props"]["areas"], picture.size), (2, (3000, 2000)))
        self.assertEqual(int(((out[..., 0] > 200) & (out[..., 1] < 60)).sum()), 0)   # no magenta left
        self.assertLess(np.abs(out[100:161, 100:161].astype(float) - ramp[100:161, 100:161]).mean(), 6)

    def test_a_large_mark_is_filled_at_a_reduced_size(self):
        ramp = np.linspace(30, 220, 2400)[None, :, None].repeat(1600, axis=0).repeat(3, axis=2).astype(np.uint8)
        scene = Image.fromarray(ramp)
        picture, result = self.erased(self.save("wide.png", scene), box="0.1,0.1 0.9,0.9", margin=0)
        out = np.asarray(picture)
        self.assertEqual(picture.size, (2400, 1600))
        self.assertLess(np.abs(out[160:1440, 240:2160].astype(float) - ramp[160:1440, 240:2160]).mean(), 8)
        self.assertTrue(np.array_equal(out[:160], ramp[:160]))

    def test_keeps_gray_16_bit_transparency_and_turns_a_jpeg_into_a_png(self):
        clean = self.stripes(128)
        gray = Image.fromarray(clean[..., 0])
        picture, _ = self.erased(self.save("g.png", gray), margin=0)
        self.assertEqual(picture.mode, "L")
        deep = Image.fromarray(clean[..., 0].astype(np.uint16) * 257)
        picture, result = self.erased(self.save("deep.png", deep), margin=0)
        self.assertEqual((result["props"]["mode"], np.asarray(picture)[0, 0]), ("I;16", np.asarray(deep)[0, 0]))
        rgba = Image.fromarray(clean).convert("RGBA")
        rgba.putalpha(Image.fromarray(np.tile(np.arange(128, dtype=np.uint8) * 2, (128, 1))))
        picture, _ = self.erased(self.save("a.png", rgba), margin=0)
        self.assertEqual(picture.mode, "RGBA")
        self.assertTrue(np.array_equal(np.asarray(picture)[..., 3], np.asarray(rgba)[..., 3]))
        path = self.save("photo.jpg", Image.fromarray(clean), quality=90)
        picture, result = self.erased(path, box="10,10 40,40", margin=0)
        with Image.open(path) as original:
            decoded = np.asarray(original.convert("RGB"))
        self.assertEqual(result["format"], "png")
        self.assertTrue(np.array_equal(np.asarray(picture)[60:], decoded[60:]))   # not compressed a second time

    def test_the_same_picture_gives_the_same_file_when_erased(self):
        path = self.save("same.png", Image.fromarray(self.stripes(160)))
        files = []
        for _ in range(2):
            with open(self.erase(path)["result"]["outputs"]["image"]["path"], "rb") as f:
                files.append(f.read())
        self.assertEqual(files[0], files[1])

    def test_refuses_what_it_cannot_erase(self):
        path = self.save("plain.png", Image.fromarray(self.stripes(64)))
        black = self.save("black.png", Image.new("L", (64, 64), 0))
        small = self.save("small-mask.png", Image.new("L", (32, 32), 255))
        frames = [Image.new("RGB", (32, 32), c) for c in ("red", "blue")]
        gif = os.path.join(self.tmp, "a.gif")
        frames[0].save(gif, save_all=True, append_images=frames[1:])
        for picture, settings, words in (
                (path, {"mask_path": black}, "nothing is marked"),
                (path, {"mask_path": small}, "the mask is 32x32"),
                (path, {"box": "0,0 64,64"}, "the whole picture"),
                (path, {"box": "100,100 200,200"}, "covers nothing"),
                (path, {"box": " ; "}, "nothing is marked"),
                (gif, {}, "animation")):
            error = self.erase(picture, **settings)["error"]["data"]
            self.assertEqual(error["code"], "input.unsupported", settings)
            self.assertIn(words, error["message"])
            self.assertTrue(error["fix"])
        self.assertEqual(self.erase(path, box="half")["error"]["data"]["code"], "provider.failed")


if __name__ == "__main__":
    unittest.main()
