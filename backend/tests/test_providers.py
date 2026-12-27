import asyncio

import pytest

from app.models.schemas import DatasetRecord
from app.providers import huggingface, openml, uci
from app.providers.base import ProviderError


def test_dataset_record_preserves_extracted_and_nested_metadata():
    raw_metadata = {
        "huggingface_api": {"cardData": {"description": "Card text"}},
        "dataset_viewer": {
            "configurations": [{"config": "main", "num_rows": 150, "num_columns": 5}],
            "splits": [{"config": "main", "split": "validation"}],
        },
    }
    record = DatasetRecord.model_validate({
        "id": "huggingface:sample/iris",
        "provider": "Hugging Face",
        "name": "sample/iris",
        "description": "Card text",
        "instances": "150",
        "features_count": "5",
        "features": ["sepal_length", "sepal_width"],
        "target": "species",
        "task": "classification",
        "license": "cc-by-4.0",
        "metadata": raw_metadata,
    })
    restored = DatasetRecord.model_validate(record.model_dump(mode="json"))

    assert restored.instances == 150
    assert restored.features_count == 5
    assert restored.description == "Card text"
    assert restored.metadata == raw_metadata


@pytest.mark.asyncio
async def test_huggingface_enriches_from_viewer_size_splits_and_first_rows(monkeypatch):
    calls = []

    async def fake(url, params=None, **kwargs):
        calls.append((url, params))
        if url == huggingface.BASE:
            return [{
                "id": "sample/houses",
                "description": "House prices",
                "tags": ["license:mit", "task_categories:tabular-regression"],
                "downloads": 20,
            }]
        if url.endswith("/size"):
            return {"size": {
                "configs": [
                    {"config": "small", "num_rows": 7, "num_columns": 2},
                    {"config": "full", "num_rows": 22, "num_columns": 3},
                ],
                "splits": [
                    {"config": "small", "split": "validation", "num_rows": 7, "num_columns": 2},
                    {"config": "full", "split": "holdout", "num_rows": 2, "num_columns": 3},
                    {"config": "full", "split": "dev", "num_rows": 20, "num_columns": 3},
                ],
            }}
        if url.endswith("/splits"):
            return {"splits": [
                {"config": "small", "split": "validation"},
                {"config": "full", "split": "holdout"},
                {"config": "full", "split": "dev"},
            ]}
        if url.endswith("/first-rows"):
            assert params == {"dataset": "sample/houses", "config": "full", "split": "dev"}
            return {"features": [
                {"name": "Square Footage"},
                {"name": "square footage"},
                {"name": "House Price"},
            ]}
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(huggingface, "get_json", fake)
    rows = await huggingface.search("house prices", 10)

    assert len(rows) == 1
    dataset = rows[0]
    assert dataset.description == "House prices"
    assert dataset.license == "mit"
    assert dataset.task == "tabular-regression"
    assert dataset.instances == 22
    assert dataset.features_count == 3
    assert dataset.features == ["Square Footage", "House Price"]
    assert dataset.metadata["dataset_viewer"]["selected_config"] == "full"
    assert dataset.metadata["dataset_viewer"]["selected_split"] == "dev"
    assert {params.get("config") for url, params in calls if url.endswith("/first-rows")} == {"full"}


@pytest.mark.asyncio
async def test_huggingface_enriches_records_beyond_previous_cap(monkeypatch):
    viewer_reads = 0

    async def fake(url, params=None, **kwargs):
        nonlocal viewer_reads
        if url == huggingface.BASE:
            return [{
                "id": f"sample/dataset-{index}",
                "description": f"Dataset {index}",
                "tags": ["license:mit", "task_categories:tabular-classification"],
            } for index in range(10)]
        if url.endswith("/size"):
            return {"size": {
                "configs": [{"config": "data", "num_rows": 100, "num_columns": 2}],
                "splits": [{"config": "data", "split": "validation", "num_rows": 100, "num_columns": 2}],
            }}
        if url.endswith("/splits"):
            return {"splits": [{"config": "data", "split": "validation"}]}
        if url.endswith("/first-rows"):
            viewer_reads += 1
            return {"features": [{"name": "feature"}, {"name": "label"}]}
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(huggingface, "get_json", fake)
    rows = await huggingface.search("sample", 10)

    assert viewer_reads == 10
    assert rows[-1].instances == 100
    assert rows[-1].features_count == 2
    assert rows[-1].features == ["feature", "label"]


@pytest.mark.asyncio
async def test_huggingface_viewer_timeout_preserves_search_metadata(monkeypatch):
    async def fake(url, params=None, **kwargs):
        if url == huggingface.BASE:
            return [{
                "id": "sample/iris",
                "tags": ["license:cc-by-4.0", "task_categories:tabular-classification"],
                "cardData": {
                    "description": "Iris dataset",
                    "features": [{"name": "sepal_length"}, {"name": "class"}],
                },
            }]
        raise ProviderError("request timed out")

    monkeypatch.setattr(huggingface, "get_json", fake)
    rows = await huggingface.search("iris", 5)

    assert rows[0].description == "Iris dataset"
    assert rows[0].license == "cc-by-4.0"
    assert rows[0].features == ["sepal_length", "class"]
    assert rows[0].features_count == 2
    assert rows[0].instances is None


@pytest.mark.asyncio
async def test_huggingface_normalizes_missing_and_card_metadata(monkeypatch):
    async def fake(*args, **kwargs):
        return [{
            "id": "sample/iris",
            "num_rows": "150",
            "cardData": {
                "features": [{"name": "petal"}, {"name": "petal"}],
                "license": "cc-by-4.0",
            },
            "tags": ["task_categories:tabular-classification"],
        }]

    monkeypatch.setattr(huggingface, "get_json", fake)
    dataset = (await huggingface.search("iris", 4))[0]
    assert dataset.instances == 150
    assert dataset.features == ["petal"]
    assert dataset.features_count == 1
    assert dataset.task == "tabular-classification"
    assert dataset.description is None
    assert dataset.metadata["huggingface_api"]["id"] == "sample/iris"


@pytest.mark.asyncio
async def test_openml_enriches_description_qualities_and_feature_types(monkeypatch):
    quality_rows = [
        {"name": "NumberOfClasses", "value": "3.0"},
        {"name": "NumberOfFeatures", "value": "5.0"},
        {"name": "NumberOfInstances", "value": "150.0"},
        {"name": "NumberOfMissingValues", "value": "0.0"},
        {"name": "NumberOfInstancesWithMissingValues", "value": "0.0"},
        {"name": "NumberOfNumericFeatures", "value": "4.0"},
        {"name": "NumberOfSymbolicFeatures", "value": "1.0"},
    ]

    async def fake(url, params=None, **kwargs):
        if url.endswith("/list/data_name/iris/limit/10"):
            return {"data": {"dataset": [{
                "did": "61", "name": "iris", "default_target_attribute": "class",
                "quality": quality_rows,
            }]}}
        if url.endswith("/data/61"):
            return {"data_set_description": {
                "id": "61", "name": "iris",
                "description": "Iris data with attribute documentation.",
                "default_target_attribute": "class", "licence": "Public",
            }}
        if url.endswith("/qualities/61"):
            return {"data_qualities": {"quality": quality_rows}}
        if url.endswith("/features/61"):
            return {"data_features": {"feature": [
                {"name": "sepal_length", "data_type": "numeric", "is_target": "false"},
                {"name": "petal_width", "data_type": "numeric", "is_target": "false"},
                {"name": "species", "data_type": "nominal", "is_target": "true"},
            ]}}
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(openml, "get_json", fake)
    dataset = (await openml.search("iris", 10))[0]

    assert dataset.description.startswith("Iris data")
    assert dataset.instances == 150
    assert dataset.features_count == 5
    assert dataset.features == ["sepal_length", "petal_width", "species"]
    assert dataset.target == "class"
    assert dataset.task == "classification"
    assert dataset.license == "Public"
    assert dataset.missing_values == "0 missing values; 0 instances contain missing values"
    assert dataset.metadata["numeric_feature_count"] == 4
    assert dataset.metadata["categorical_features"] == ["species"]
    assert "NumberOfClasses" in dataset.metadata["quality_metrics"]


@pytest.mark.asyncio
async def test_openml_enriches_records_beyond_previous_cap(monkeypatch):
    detail_calls = 0
    active_calls = 0
    max_active_calls = 0

    async def fake(url, params=None, **kwargs):
        nonlocal detail_calls, active_calls, max_active_calls
        if "/list/" in url:
            return {"data": {"dataset": [
                {"did": str(index), "name": f"dataset-{index}"}
                for index in range(10)
            ]}}
        if url.endswith("/data/" + url.rsplit("/", 1)[-1]):
            detail_calls += 1
            active_calls += 1
            max_active_calls = max(max_active_calls, active_calls)
            try:
                await asyncio.sleep(0.001)
                return {"data_set_description": {
                    "id": url.rsplit("/", 1)[-1],
                    "name": f"dataset-{url.rsplit('/', 1)[-1]}",
                    "description": "OpenML record description",
                }}
            finally:
                active_calls -= 1
        if "/qualities/" in url:
            return {"data_qualities": {"quality": [
                {"name": "NumberOfInstances", "value": "50"},
                {"name": "NumberOfFeatures", "value": "3"},
            ]}}
        if "/features/" in url:
            return {"data_features": {"feature": []}}
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(openml, "get_json", fake)
    rows = await openml.search("iris", 10)

    assert detail_calls == 10
    assert max_active_calls <= openml.MAX_METADATA_CONCURRENCY
    assert rows[-1].description == "OpenML record description"
    assert rows[-1].instances == 50
    assert rows[-1].features_count == 3


@pytest.mark.asyncio
async def test_openml_does_not_infer_task_without_class_count(monkeypatch):
    async def fake(url, params=None, **kwargs):
        if "/list/" in url:
            return {"data": {"dataset": [{
                "did": "9", "name": "unknown task", "default_target_attribute": "target",
            }]}}
        if url.endswith("/features/9"):
            return {"data_features": {"feature": []}}
        raise ProviderError("optional endpoint unavailable")

    monkeypatch.setattr(openml, "get_json", fake)
    dataset = (await openml.search("unknown task", 5))[0]
    assert dataset.task is None
    assert dataset.target == "target"


@pytest.mark.asyncio
async def test_openml_infers_regression_only_from_zero_classes(monkeypatch):
    async def fake(url, params=None, **kwargs):
        if "/list/" in url:
            return {"data": {"dataset": [{
                "did": "10", "name": "regression", "default_target_attribute": "value",
            }]}}
        if url.endswith("/qualities/10"):
            return {"data_qualities": {"quality": [
                {"name": "NumberOfClasses", "value": "0.0"},
            ]}}
        raise ProviderError("optional endpoint unavailable")

    monkeypatch.setattr(openml, "get_json", fake)
    dataset = (await openml.search("regression", 5))[0]
    assert dataset.task == "regression"


@pytest.mark.asyncio
async def test_openml_optional_failure_retains_listing_metadata(monkeypatch):
    async def fake(url, params=None, **kwargs):
        if "/list/" in url:
            return {"data": {"dataset": [{
                "did": "61", "name": "iris", "NumberOfInstances": "150",
                "NumberOfFeatures": "5", "default_target_attribute": "class",
                "quality": [{"name": "NumberOfClasses", "value": "3"}],
            }]}}
        raise ProviderError("timeout")

    monkeypatch.setattr(openml, "get_json", fake)
    dataset = (await openml.search("iris", 5))[0]
    assert dataset.instances == 150
    assert dataset.features_count == 5
    assert dataset.task == "classification"

@pytest.mark.asyncio
async def test_openml_retries_unsupported_phrase_with_relevant_term(monkeypatch):
    async def fake(url, params=None, **kwargs):
        if "/data_name/house%20price%20prediction/" in url:
            raise ProviderError("HTTP 412")
        if "/data_name/housing/" in url:
            return {"data": {"dataset": [{
                "did": "42165", "name": "house_sales",
                "NumberOfInstances": "21613", "NumberOfFeatures": "21",
            }]}}
        raise ProviderError("optional endpoint unavailable")

    monkeypatch.setattr(openml, "get_json", fake)
    dataset = (await openml.search("house price prediction", 5))[0]
    assert dataset.id == "openml:42165"
    assert dataset.instances == 21613
    assert dataset.features_count == 21


@pytest.mark.asyncio
async def test_uci_normalizes_catalogue_variables_and_list_fields(monkeypatch):
    async def fake(url, params=None, **kwargs):
        if url.endswith("/list"):
            return {"status": 200, "data": [{"id": 53, "name": "Iris"}]}
        return {"status": 200, "data": {
            "uci_id": 53,
            "name": "Iris",
            "abstract": "Iris plant classification data",
            "repository_url": "https://archive.ics.uci.edu/dataset/53/iris",
            "num_instances": "150",
            "num_features": "4",
            "license": "CC BY 4.0",
            "target_col": ["class"],
            "tasks": ["Classification"],
            "has_missing_values": "no",
            "variables": [
                {"name": "sepal length", "role": "Feature", "type": "Continuous"},
                {"name": "sepal length", "role": "Feature", "type": "Continuous"},
                {"name": "class", "role": "Target", "type": "Categorical"},
            ],
        }}

    monkeypatch.setattr(uci, "get_json", fake)
    dataset = (await uci.search("iris", 10))[0]
    assert dataset.name == "Iris"
    assert dataset.description == "Iris plant classification data"
    assert dataset.instances == 150
    assert dataset.features_count == 4
    assert dataset.target == "class"
    assert dataset.features == ["sepal length"]
    assert dataset.task == "Classification"
    assert dataset.missing_values == "no"
    assert dataset.license == "CC BY 4.0"
    assert len(dataset.metadata["variables"]) == 3


@pytest.mark.asyncio
async def test_uci_detail_timeout_falls_back_to_catalogue(monkeypatch):
    async def fake(url, params=None, **kwargs):
        if url.endswith("/list"):
            return {"status": 200, "data": [{"id": 7, "name": "Catalogue dataset"}]}
        raise ProviderError("request timed out")

    monkeypatch.setattr(uci, "get_json", fake)
    rows = await uci.search("catalogue", 5)
    assert rows[0].name == "Catalogue dataset"
    assert rows[0].url == "https://archive.ics.uci.edu/dataset/7"
    assert rows[0].description is None
    assert rows[0].features == []


@pytest.mark.asyncio
async def test_uci_enriches_all_search_results_with_bounded_concurrency(monkeypatch):
    detail_calls = 0
    active_calls = 0
    max_active_calls = 0

    async def fake(url, params=None, **kwargs):
        nonlocal detail_calls, active_calls, max_active_calls
        if url.endswith("/list"):
            return {"status": 200, "data": [
                {"id": dataset_id, "name": f"Dataset {dataset_id}"}
                for dataset_id in range(1, 14)
            ]}
        detail_calls += 1
        active_calls += 1
        max_active_calls = max(max_active_calls, active_calls)
        try:
            await asyncio.sleep(0.001)
            return {"status": 200, "data": {
                "uci_id": params["id"],
                "name": f"Dataset {params['id']}",
                "num_instances": 12,
                "num_features": 2,
                "variables": [{"name": "feature", "role": "Feature"}],
            }}
        finally:
            active_calls -= 1

    monkeypatch.setattr(uci, "get_json", fake)
    rows = await uci.search("dataset", 20)
    assert len(rows) == 13
    assert detail_calls == 13
    assert max_active_calls <= uci.MAX_DETAIL_CONCURRENCY
    assert rows[-1].features == ["feature"]
