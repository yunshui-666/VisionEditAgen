from io import BytesIO
from pathlib import Path
import os
import re
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps


class ImageStore:
    def __init__(self, root: Path, max_pixels: int):
        self.root = (root / "assets").resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_pixels = max_pixels

    def path(self, key: str) -> Path:
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}/[a-zA-Z0-9_-]{1,100}\.png", key):
            raise ValueError("资产标识不合法")
        path = (self.root / key).resolve()
        if self.root not in path.parents:
            raise ValueError("资产目录越界")
        return path

    def save(self, key: str, image: np.ndarray) -> None:
        self.save_path(self.path(key), image)

    @staticmethod
    def save_path(path: Path, image: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(f".{uuid4().hex}.tmp")
        try:
            Image.fromarray(image).save(temp, format="PNG")
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    def normalize(self, data: bytes) -> np.ndarray:
        try:
            with Image.open(BytesIO(data)) as image:
                if image.format not in {"PNG", "JPEG", "WEBP"} or getattr(image, "is_animated", False):
                    raise ValueError("支持静态 PNG、JPEG 和 WebP")
                if min(image.size) < 16 or image.width * image.height > self.max_pixels:
                    raise ValueError("图片像素数超出限制，或一边小于 16 像素")
                oriented = ImageOps.exif_transpose(image)
                if "A" in oriented.getbands() or "transparency" in oriented.info:
                    rgba = oriented.convert("RGBA")
                    background = Image.new("RGBA", rgba.size, "white")
                    background.alpha_composite(rgba)
                    oriented = background
                return np.asarray(oriented.convert("RGB"))
        except (OSError, Image.DecompressionBombError) as error:
            raise ValueError("无法解码图片或图片超过安全像素上限") from error
