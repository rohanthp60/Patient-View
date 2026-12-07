import math
import random

from PIL import Image, ImageDraw

from organ import Kidney


def _square_to_disk(x: float, y: float) -> tuple[float, float]:
    disk_x = x * math.sqrt(max(0.0, 1 - y * y / 2))
    disk_y = y * math.sqrt(max(0.0, 1 - x * x / 2))
    return disk_x, disk_y


def render_kidney(
    kidney: Kidney,
    size: int = 512,
    seed: int | None = None,
) -> Image.Image:
    """Render nephron survival and size in a grayscale, ultrasound-inspired image."""
    if not isinstance(size, int) or isinstance(size, bool) or size < 64:
        raise ValueError("size must be an integer of at least 64 pixels")

    nephrons = kidney.nephrons
    if not nephrons:
        raise ValueError("cannot render a kidney with no nephrons")

    nephron_visuals = []
    for index, nephron in enumerate(nephrons):
        try:
            integrity = float(nephron.integrity)
        except (AttributeError, TypeError, ValueError) as error:
            raise ValueError(f"nephron {index} has an invalid integrity value") from error
        if not math.isfinite(integrity):
            raise ValueError(f"nephron {index} has a non-finite integrity value")
        integrity = min(1.0, max(0.0, integrity))
        nephron_size_scale = float(nephron.get_size_scale())
        if not math.isfinite(nephron_size_scale) or nephron_size_scale < 0:
            raise ValueError(f"nephron {index} has an invalid size scale")
        nephron_visuals.append(
            (integrity, nephron.is_alive(), nephron_size_scale)
        )

    kidney_size_scale = float(kidney.get_size_scale())
    if not math.isfinite(kidney_size_scale) or kidney_size_scale < 0:
        raise ValueError("kidney has an invalid size scale")
    kidney_size_scale = min(1.38, max(0.4, kidney_size_scale))

    image = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(image)
    mask = Image.new("L", (size, size), 0)
    mask_draw = ImageDraw.Draw(mask)

    center = (size - 1) / 2
    radius_x = size * 0.33 * kidney_size_scale
    radius_y = size * 0.36 * kidney_size_scale
    bounds = (
        center - radius_x,
        center - radius_y,
        center + radius_x,
        center + radius_y,
    )
    draw.ellipse(bounds, fill=24)
    mask_draw.ellipse(bounds, fill=255)

    rng = random.Random(seed)
    pixels = image.load()
    mask_pixels = mask.load()
    for _ in range(size * size // 80):
        x = rng.randrange(size)
        y = rng.randrange(size)
        if mask_pixels[x, y]:
            pixels[x, y] = min(255, max(0, pixels[x, y] + rng.randint(-24, 30)))

    grid_size = math.ceil(math.sqrt(len(nephron_visuals)))
    cell_radius = max(1.0, min(radius_x, radius_y) / grid_size * 0.62)

    for index, (integrity, is_alive, nephron_size_scale) in enumerate(nephron_visuals):
        row, column = divmod(index, grid_size)
        square_x = 2 * (column + 0.5) / grid_size - 1
        square_y = 2 * (row + 0.5) / grid_size - 1
        disk_x, disk_y = _square_to_disk(square_x, square_y)
        x = center + disk_x * radius_x
        y = center + disk_y * radius_y

        cell_scale = (0.6 + 0.4 * integrity) * min(nephron_size_scale, 1.5)
        cell_size = max(1.0, cell_radius * cell_scale)
        brightness = 88 if is_alive else 255
        cell_bounds = (
            x - cell_size,
            y - cell_size,
            x + cell_size,
            y + cell_size,
        )
        outline = 64 if is_alive else 255
        draw.ellipse(cell_bounds, fill=brightness, outline=outline)

        scar_count = round((1 - integrity) * 8) if is_alive else 0
        for _ in range(scar_count):
            angle = rng.uniform(0, math.tau)
            distance = cell_size * math.sqrt(rng.random()) * 0.65
            scar_x = x + math.cos(angle) * distance
            scar_y = y + math.sin(angle) * distance
            scar_radius = max(0.6, cell_size * 0.12)
            draw.ellipse(
                (
                    scar_x - scar_radius,
                    scar_y - scar_radius,
                    scar_x + scar_radius,
                    scar_y + scar_radius,
                ),
                fill=rng.randint(160, 195),
            )

    kidney_pixels = [
        y * size + x
        for y in range(size)
        for x in range(size)
        if mask_pixels[x, y]
    ]
    whitening_rng = random.Random(seed)
    for position in whitening_rng.sample(
        kidney_pixels, round(len(kidney_pixels) * 0.1)
    ):
        pixels[position % size, position // size] = 255

    return Image.composite(image, Image.new("L", (size, size), 0), mask)
