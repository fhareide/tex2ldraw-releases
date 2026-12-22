"""Stack a texture (over the part colour) above its rendered conversion."""
import sys
from PIL import Image

src, rendered, out = sys.argv[1:4]
a = Image.open(src).convert("RGBA")
bg = Image.new("RGBA", a.size, (255, 255, 255, 255))
top = Image.alpha_composite(bg, a).convert("RGB")
bot = Image.open(rendered).convert("RGB").resize(top.size)
w = 900
top = top.resize((w, int(top.height * w / top.width)))
bot = bot.resize(top.size)
im = Image.new("RGB", (w, top.height * 2 + 10), (255, 0, 255))
im.paste(top, (0, 0)); im.paste(bot, (0, top.height + 10))
im.save(out)
