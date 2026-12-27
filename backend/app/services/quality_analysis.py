from app.models.schemas import DatasetRecord
def quality_summary(item: DatasetRecord):
    return {"instances":item.instances,"features":item.features_count,"missing_values":item.missing_values,"metadata_fields_present":sum(v is not None for v in [item.description,item.license,item.instances,item.features_count,item.task,item.url])}
