from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit
import os
import re

from dotenv import dotenv_values
from pydantic import BaseModel, Field, model_validator

from backend.models import ProviderName

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseModel):
    data_dir: Path = ROOT / "data"
    default_provider: ProviderName = "mock"
    deepseek_api_key: str = Field(default="", repr=False)
    dashscope_api_key: str = Field(default="", repr=False)
    ark_api_key: str = Field(default="", repr=False)
    dashscope_workspace_id: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    dashscope_base_url: str = "https://dashscope.aliyuncs.com"
    ark_base_url: str = "https://ark.cn-beijing.volces.com/api/v3"
    deepseek_model: str = "deepseek-flash"
    qwen_vl_model: str = "qwen3-vl-plus"
    max_upload_mb: int = Field(default=12, ge=1, le=25)
    max_pixels: int = Field(default=8_000_000, ge=65536, le=20_000_000)
    max_api_calls: int = Field(default=100, ge=1, le=500)
    max_seconds: float = Field(default=480, gt=0, le=7200)
    max_budget_cny: float = Field(default=10, ge=0, le=1000)
    chat_timeout: float = Field(default=45, gt=0, le=240)
    poll_interval: float = Field(default=2, gt=0, le=30)
    poll_timeout: float = Field(default=130, gt=0, le=1800)
    network_retries: int = Field(default=2, ge=0, le=5)
    max_concurrent_jobs: int = Field(default=2, ge=1, le=8)
    max_final_repairs: int = Field(default=2, ge=0, le=3)
    grounding_confidence: float = Field(default=0.65, ge=0, le=1)
    semantic_min: float = Field(default=0.7, ge=0, le=1)
    ssim_min: float = Field(default=0.90, ge=-1, le=1)
    mae_max: float = Field(default=10, ge=0, le=255)
    changed_ratio_max: float = Field(default=0.12, ge=0, le=1)
    changed_pixel_threshold: int = Field(default=16, ge=0, le=255)
    # Conservative local estimates per request, in CNY. Review for the configured models.
    deepseek_call_cny: float = Field(default=0.15, gt=0)
    qwen_call_cny: float = Field(default=0.35, gt=0)
    wanx_image_cny: float = Field(default=0.25, gt=0)
    wanx27_image_cny: float = Field(default=0.50, gt=0)
    seedream_image_cny: float = Field(default=0.50, gt=0)
    secure_cookie: bool = False
    public_origin: str = ""

    @model_validator(mode="after")
    def valid_api_origins(self):
        for url in (self.deepseek_base_url, self.dashscope_base_url, self.ark_base_url):
            parsed = urlsplit(url)
            if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
                raise ValueError("模型 API 地址必须为 HTTPS")
            if parsed.query or parsed.fragment:
                raise ValueError("模型 API 地址不能包含查询参数或片段")
        if self.dashscope_workspace_id and not re.fullmatch(r"[a-zA-Z0-9-]+", self.dashscope_workspace_id):
            raise ValueError("DASHSCOPE_WORKSPACE_ID 格式有误")
        return self

    @property
    def dashscope_origin(self) -> str:
        if self.dashscope_workspace_id:
            return f"https://{self.dashscope_workspace_id}.cn-beijing.maas.aliyuncs.com"
        return self.dashscope_base_url.rstrip("/")

    @property
    def cloud_available(self) -> bool:
        return bool(self.deepseek_api_key and self.dashscope_api_key)

    @property
    def seedream_available(self) -> bool:
        return bool(self.cloud_available and self.ark_api_key)


def load_settings(path: Optional[Path] = None) -> Settings:
    env = dotenv_values(path or ROOT / ".env")
    values = {}
    for field in Settings.model_fields:
        key = field.upper()
        value = os.environ.get(key, env.get(key))
        if value is not None and value != "":
            values[field] = value
    if "data_dir" in values:
        values["data_dir"] = ROOT / values["data_dir"]
    return Settings.model_validate(values)
