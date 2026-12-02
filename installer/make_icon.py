"""Draws the app icon (the same blue tile and magnifier as the tray icon) as an .ico."""

import sys

from PIL import Image, ImageDraw

S = 1024  # draw large, then let Pillow downsample for each icon size
img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
d.rounded_rectangle((32, 32, S - 32, S - 32), radius=224, fill="#4f7df0")
w = 96
d.ellipse((240, 240, 624, 624), outline="white", width=w)
d.line((592, 592, 784, 784), fill="white", width=w)
d.ellipse((784 - w // 2, 784 - w // 2, 784 + w // 2, 784 + w // 2), fill="white")
img.save(sys.argv[1], sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
