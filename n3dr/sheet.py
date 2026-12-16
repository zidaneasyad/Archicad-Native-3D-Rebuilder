"""Image sheets with Pillow only: titled panels in a grid (survey sheet, confidence sheet)."""
from PIL import Image, ImageDraw, ImageFont


def font(size):
    return ImageFont.load_default(size)


def panel(img, w, h, title, draw=None):
    """One w x h cell: title on top, the image scaled to fit below. draw(d, to_px): marks in image pixel coordinates."""
    cell = Image.new("RGB", (w, h), "white")
    box = (w - 90, h - 50)
    k = min(box[0] / img.width, box[1] / img.height)
    small = img.convert("RGB").resize((max(1, round(img.width * k)), max(1, round(img.height * k))), Image.Resampling.LANCZOS)
    cell.paste(small, (70, 34))
    d = ImageDraw.Draw(cell)
    d.text((70, 8), title, fill="black", font=font(16))
    if draw:
        draw(d, lambda x, y: (70 + x * k, 34 + y * k), (70, 34, 70 + small.width, 34 + small.height))
    return cell


def sheet(cells, cols, title, legend=()):
    """Cells in a grid under a title line; legend = [(colour, text)]."""
    w, h = cells[0].size
    rows = -(-len(cells) // cols)
    out = Image.new("RGB", (cols * w, rows * h + 50), "white")
    d = ImageDraw.Draw(out)
    d.text((16, 14), title, fill="black", font=font(20))
    x = out.width - 16
    for colour, text in reversed(list(legend)):
        x -= d.textlength(text, font=font(17)) + 44
        d.rectangle([x, 15, x + 22, 35], fill=tuple(colour))
        d.text((x + 28, 14), text, fill="black", font=font(17))
    for i, c in enumerate(cells):
        out.paste(c, ((i % cols) * w, 50 + (i // cols) * h))
    return out
