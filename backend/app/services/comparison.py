from app.models.schemas import DatasetRecord

FIELDS = [
    "provider",
    "name",
    "compatibility_score",
    "description",
    "task",
    "instances",
    "features_count",
    "features",
    "target",
    "license",
    "missing_values",
    "url",
]


def compare(datasets: list[DatasetRecord]):
    return {
        "fields": FIELDS,
        "datasets": [
            {field: getattr(item, field) for field in FIELDS}
            for item in datasets
        ],
    }
