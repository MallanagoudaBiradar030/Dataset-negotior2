from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator

ProviderName = Literal["huggingface", "openml", "uci"]

class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    providers: list[ProviderName] = Field(default_factory=lambda: ["huggingface", "openml", "uci"])
    limit: int = Field(default=30, ge=1, le=100)
    @field_validator("providers")
    @classmethod
    def unique_providers(cls, value):
        return list(dict.fromkeys(value))

class TaskAnalysis(BaseModel):
    original_query: str
    task_type: str
    domain: str
    keywords: list[str]
    expanded_queries: list[str]
    expected_target: str | None = None
    expected_features: list[str] = Field(default_factory=list)

class DatasetRecord(BaseModel):
    id: str
    provider: str
    name: str
    description: str | None = None
    url: str | None = None
    license: str | None = None
    instances: int | None = None
    features_count: int | None = None
    features: list[str] = Field(default_factory=list)
    target: str | None = None
    task: str | None = None
    missing_values: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    scores: dict[str, float] = Field(default_factory=dict)
    compatibility_score: float = 0
    explanation: str = ""

class SearchResponse(BaseModel):
    analysis: TaskAnalysis
    results: list[DatasetRecord]
    providers: dict[str, dict[str, Any]]
    total: int

class CompareRequest(BaseModel):
    dataset_ids: list[str] = Field(min_length=2, max_length=10)
    datasets: list[DatasetRecord] = Field(default_factory=list)
