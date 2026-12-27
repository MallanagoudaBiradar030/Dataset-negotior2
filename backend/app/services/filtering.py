from app.models.schemas import DatasetRecord
def filter_results(items: list[DatasetRecord], provider: str | None=None, min_score: float=0):
    return [x for x in items if (not provider or x.provider.lower()==provider.lower()) and x.compatibility_score>=min_score]
