import base64
import binascii
from io import BytesIO
import math
from pathlib import Path
from typing import Callable

import httpx
import numpy as np
from PIL import Image

from backend.config import Settings
from backend.models import Error, ProviderError
from backend.providers.base import CallJournal, Capabilities, EditRequest
from backend.providers.cloud import checked_json, data_uri


class SeedreamProvider:
    capabilities = Capabilities("seedream", "doubao-seedream-5-5-261028", mask=False, full_image=True)

    def __init__(self, settings: Settings, client: httpx.Client):
        self.settings = settings
        self.client = client

    def edit(self, request: EditRequest, journal: CallJournal,
             save: Callable[[Path, np.ndarray], None]) -> None:
        journal.check()
        if request.target_path.is_file():
            return
        if request.mask:
            raise ProviderError("当前 Seedream 接口只接受全图指令，不消费 Mask")
        if journal.lookup(request.key):
            raise ProviderError("上次 Seedream 请求未保存可复用的图片，为避免重复计费未重发")
        source = request.image.read_bytes()
        with Image.open(BytesIO(source)) as image:
            width, height = image.size
        if not 1/16 <= width/height <= 16 or len(source) > 30_000_000:
            raise ProviderError("Seedream 要求参考图宽高比在 1:16–16:1，且不超过 30 MB",
                                Error.GENERATION_FAILED)
        out_width, out_height = self._size(width, height)
        body = {
            "model": self.capabilities.model,
            "prompt": request.prompt,
            "image": data_uri(source),
            "size": f"{out_width}x{out_height}",
            "response_format": "b64_json",
            "output_format": "png",
            "background": "opaque",
            "stream": False,
            "sequential_image_generation": "disabled",
            "watermark": False,
        }
        journal.consume("seedream.generate", self.settings.seedream_image_cny, key=request.key)
        try:
            response = self.client.post(self.settings.ark_base_url.rstrip("/") + "/images/generations",
                                        json=body, headers={"Authorization": f"Bearer {self.settings.ark_api_key}"},
                                        timeout=min(journal.check(), self.settings.poll_timeout))
            result = checked_json(response)
        except httpx.RequestError as error:
            raise ProviderError("Seedream 提交状态未知，为避免重复计费未重发") from error

        try:
            encoded = result["data"][0]["b64_json"]
            if not isinstance(encoded, str) or len(encoded) > 40_000_000:
                raise ValueError("Seedream 图像响应大小或格式异常")
            with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as edited:
                if edited.size != (out_width, out_height):
                    raise ProviderError("Seedream 输出画幅与请求不一致，无法可靠映射坐标",
                                        Error.GENERATION_FAILED, retryable=True)
                rgb = edited.convert("RGB")
                if rgb.size != (width, height):
                    rgb = rgb.resize((width, height), Image.Resampling.LANCZOS)
                save(request.target_path, np.asarray(rgb))
        except (IndexError, KeyError, TypeError, ValueError, OSError, binascii.Error,
                Image.DecompressionBombError) as error:
            raise ProviderError("Seedream 没有返回有效 Base64 图像", Error.GENERATION_FAILED) from error
        journal.record(request.key, {"stage": "saved"})

    @staticmethod
    def _size(width: int, height: int) -> tuple[int, int]:
        area = width * height
        if 921_600 <= area <= 8_294_400:
            return width, height
        # Stay a small distance from the documented bounds to absorb integer rounding.
        target = 940_000 if area < 921_600 else 8_200_000
        scale = math.sqrt(target / area)
        return round(width * scale), round(height * scale)
