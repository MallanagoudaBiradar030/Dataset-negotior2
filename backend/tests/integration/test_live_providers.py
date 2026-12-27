import os

import pytest

from app.providers import huggingface, openml, uci

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_PROVIDER_TESTS") != "1",
    reason="Set RUN_LIVE_PROVIDER_TESTS=1 to run live provider integration tests",
)


@pytest.mark.asyncio
async def test_live_huggingface_viewer_metadata():
    datasets = await huggingface.search("iris", 3)
    assert datasets
    assert all(dataset.provider == "Hugging Face" for dataset in datasets)
    assert any(dataset.url.startswith("https://huggingface.co/datasets/") for dataset in datasets)

@pytest.mark.asyncio
async def test_live_huggingface_house_price_viewer_record():
    datasets = await huggingface.search("maxfactor71/house_pricing", 5)
    dataset = next(item for item in datasets if item.id == "huggingface:maxfactor71/house_pricing")
    assert dataset.instances == 1000
    assert dataset.features_count == 8
    assert "House_Price" in dataset.features


@pytest.mark.asyncio
async def test_live_openml_description_and_quality_metadata():
    datasets = await openml.search("iris", 3)
    assert datasets
    assert all(dataset.provider == "OpenML" for dataset in datasets)
    assert any(dataset.description or dataset.instances is not None for dataset in datasets)


@pytest.mark.asyncio
async def test_live_uci_variables_and_description():
    datasets = await uci.search("iris", 3)
    assert datasets
    assert all(dataset.provider == "UCI" for dataset in datasets)
    assert any(dataset.description or dataset.features for dataset in datasets)
