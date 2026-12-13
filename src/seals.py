import numpy as np
from PIL import Image


def to_pixels(box, width, height):
    ymin, xmin, ymax, xmax = box
    return (int(ymin * height / 1000), int(xmin * width / 1000),
            int(np.ceil(ymax * height / 1000)), int(np.ceil(xmax * width / 1000)))


def color_masks(image):
    hsv = np.asarray(image.convert("HSV"), dtype=np.int32)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    gray = np.asarray(image.convert("L"), dtype=np.int32)
    red = ((hue < 14) | (hue > 240)) & (sat > 80) & (val > 40)
    yellow = (hue >= 14) & (hue <= 45) & (sat > 55) & (val > 110)
    dark = gray < 110
    marks = ((sat > 90) & (val > 60)) | dark
    return red, yellow, dark, marks


def share(mask, box):
    y0, x0, y1, x1 = box
    part = mask[y0:y1, x0:x1]
    return float(part.mean()) if part.size else 0.0


def seal_flags(red, yellow, dark, marks, boxes):
    fills = [share(red, box) for box in boxes]
    inks = [share(red & marks, box) / max(share(marks, box), 1e-6) for box in boxes]
    y_fills = [share(yellow, box) for box in boxes]
    d_shares = [share(dark, box) for box in boxes]
    flags = []
    for i, (y0, x0, y1, x1) in enumerate(boxes):
        if not 0.5 <= (y1 - y0) / max(x1 - x0, 1) <= 2.0:
            flags.append(False)
            continue
        others = [j for j in range(len(boxes)) if j != i]
        fill_base = float(np.median([fills[j] for j in others])) if others else 0.0
        ink_base = float(np.median([inks[j] for j in others])) if others else 0.0
        filled = fills[i] >= 0.35 and fills[i] >= 2 * fill_base + 0.05
        outlined = inks[i] >= 0.5 and ink_base <= 0.25

        # Dấu mộc màu vàng/nâu nhạt (như ấn dẫn thủ): hình gần vuông, nền vàng đậm hơn hẳn các box chữ chính và không có mực đen
        yellow_seal = False
        if others:
            y_base = float(np.median([y_fills[j] for j in others]))
            d_base = float(np.median([d_shares[j] for j in others]))
            yellow_seal = (y_fills[i] >= 0.30 and y_fills[i] >= 2 * y_base + 0.12
                           and d_shares[i] <= 0.05 and d_base >= 0.05)

        flags.append(filled or outlined or yellow_seal)
    return flags


def drop_seals(image_path, items):
    if not items:
        return items
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    red, yellow, dark, marks = color_masks(image)
    flags = seal_flags(red, yellow, dark, marks, [to_pixels(item["box"], width, height) for item in items])
    return [item for item, flag in zip(items, flags) if not flag]
