from app.models.schemas import DatasetRecord, TaskAnalysis
from app.services.compatibility import score_dataset
from app.utils.normalization import deduplicate

def rank(records: list[DatasetRecord], analysis: TaskAnalysis) -> list[DatasetRecord]:
    unique=deduplicate(records)
    return sorted((score_dataset(x,analysis) for x in unique),key=lambda x:x.compatibility_score,reverse=True)
