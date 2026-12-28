# Remove an object from a photo

When a stranger walks through a holiday photo, a power line crosses the sky, a date stamp sits in the
corner or a scratch runs across an old scan, mark it and an AI model paints in the background that
should be there.

```sh
bin/cw run image.restore.remove-object photo.jpg --box "0.62,0.30 0.80,0.95" -o clean.png
bin/cw run image.restore.remove-object scan.png --box "40,40 90,60; 700,410 760,470" -o fixed.png
bin/cw run image.restore.remove-object product.png --mask_path mask.png -o product-clean.png
```

On Windows use `bin\cw.cmd`. `--box` gives two opposite corners of a box around what to erase, as shares
of the picture from 0 to 1 or in pixels; separate several boxes with `;`. For an exact shape, give
`--mask_path`: a picture of the same size, white where to erase and black elsewhere. `image.segment.subject`
makes one for the main subject of a photo. `--margin` grows the mark by a share of the longer side of the
picture (0.005 by default); raise it if an outline or a soft shadow is left behind.

Every pixel outside the mark is kept exactly as it was. Transparency, gray and 16-bit gray pictures, the
colour profile and the camera orientation are kept too. A JPEG comes back as a PNG, because saving it as a
JPEG again would recompress the whole picture; convert it afterwards with `image.format.convert` if you
need a JPEG. A CMYK picture comes back as a TIFF.

The model is LaMa (big-lama, Apache-2.0), made for filling large holes, and it continues patterns such as
stripes, tiles, fences and horizons through the gap. The file is the generator of LaMa's own big-lama release,
tensor for tensor, as safetensors. It runs offline on the CPU through spandrel, with the same PyTorch as
`image.enhance.upscale`; the first use downloads about 500 MB for both, of which LaMa is 204 MB. Each mark is
filled from a crop around it that shows at least 128 pixels of its surroundings, so marks far apart are filled
separately at full size. A crop wider or taller than 1024 pixels is shrunk to 1024 for the fill, then the fill is
enlarged back, so a very large mark on a big photo comes out softer than the rest. On four CPU threads a 1024-pixel
crop takes about 6 seconds and 1.5 GB of memory; small marks take under a second. The same picture always gives
the same file.

What it paints is the model's best guess, not what was really behind the object: it is convincing for skies,
walls, grass, water and repeating patterns, and weaker where the hidden part had its own structure, such as a
face or text half covered by the object. Pictures of more than 16384 pixels a side or 64 megapixels are refused;
crop or shrink them first. Animations are refused too; take the frames out with `image.animated.extract-frames`.
