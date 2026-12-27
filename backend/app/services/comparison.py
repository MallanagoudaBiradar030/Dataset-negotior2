from app.models.schemas import DatasetRecord
def compare(datasets: list[DatasetRecord]):
    fields=["provider","name","compatibility_score","task","instances","features_count","target","license","url"]
    return {"fields":fields,"datasets":[{field:getattr(item,field,None) for field in fields} for item in datasets]}
