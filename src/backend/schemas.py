"""前后端接口的请求与响应模型，字段约定见 docs/接口文档.md。"""

from math import isfinite

from pydantic import BaseModel, ConfigDict, Field, field_validator

PIXEL_COUNT = 64
PIXEL_MIN = 0.0
PIXEL_MAX = 16.0


def _reject_non_numbers(raw):
    if not isinstance(raw, list):
        raise ValueError("values 必须是 64 个数值组成的数组")
    for value in raw:
        # bool 是 int 的子类，数字字符串也不允许，必须在进入类型转换前拦下。
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("像素必须是数值，不能是布尔值或字符串")
    return raw


def _check_pixels(values):
    if len(values) != PIXEL_COUNT:
        raise ValueError(f"values 必须恰好包含 {PIXEL_COUNT} 个像素")
    for value in values:
        if not isfinite(value):
            raise ValueError("像素必须是有限数值")
        if not PIXEL_MIN <= value <= PIXEL_MAX:
            raise ValueError(f"像素必须在 [{PIXEL_MIN:g}, {PIXEL_MAX:g}] 内")
    return values


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    model_id: str = Field(min_length=1)
    values: list[float] = Field(min_length=PIXEL_COUNT, max_length=PIXEL_COUNT)

    _numbers_only = field_validator("values", mode="before")(_reject_non_numbers)
    _in_range = field_validator("values")(_check_pixels)


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    values: list[float] = Field(min_length=PIXEL_COUNT, max_length=PIXEL_COUNT)

    _numbers_only = field_validator("values", mode="before")(_reject_non_numbers)
    _in_range = field_validator("values")(_check_pixels)


class ModelInfo(BaseModel):
    model_id: str
    display_name: str
    available: bool


class ModelsResponse(BaseModel):
    models: list[ModelInfo]


class Sample(BaseModel):
    sample_id: str
    # digits 原始像素是整数，保留整数形式返回，与接口文档示例一致。
    values: list[int | float]
    true_label: int


class SamplesResponse(BaseModel):
    samples: list[Sample]


class PredictResponse(BaseModel):
    model_id: str
    predicted_label: int
    inference_ms: float


class CompareItem(BaseModel):
    model_id: str
    predicted_label: int | None = None
    inference_ms: float | None = None
    error: str | None = None


class CompareResponse(BaseModel):
    results: list[CompareItem]
    agree: bool | None = None
