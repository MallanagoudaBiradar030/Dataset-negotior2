import re
from difflib import SequenceMatcher
from app.models.schemas import DatasetRecord, TaskAnalysis

def _tokens(text):
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))
def score_dataset(item: DatasetRecord, analysis: TaskAnalysis) -> DatasetRecord:
    text = " ".join([item.name, item.description or "", " ".join(item.features), item.task or ""])
    qt, dt = _tokens(analysis.original_query), _tokens(text)
    overlap = len(qt & dt) / max(1, len(qt))
    semantic = max(overlap, SequenceMatcher(None, analysis.original_query.lower(), text.lower()[:500]).ratio() * .65)
    task_hit = 1.0 if analysis.task_type == "general" or analysis.task_type in (item.task or "").lower() else (0.75 if analysis.task_type in (item.description or "").lower() else 0.35)
    domain_hit = 1.0 if analysis.domain != "general" and analysis.domain in text.lower() else (0.55 if overlap else 0.2)
    feature_hit = 0.8 if item.features or item.features_count else 0.35
    if analysis.expected_target and item.target and _tokens(analysis.expected_target) & _tokens(item.target): feature_hit = 1.0
    completeness = sum(v is not None and v != [] for v in [item.description,item.license,item.instances,item.features_count,item.task,item.url]) / 6
    parts={"task_relevance":round(task_hit*30,2),"semantic_similarity":round(semantic*25,2),"feature_compatibility":round(feature_hit*20,2),"domain_relevance":round(domain_hit*15,2),"metadata_completeness":round(completeness*10,2)}
    item.scores=parts
    item.compatibility_score=round(sum(parts.values()),2)
    item.explanation=f"Ranked using task, text relevance, feature availability, domain match and metadata completeness. Strongest signal: {max(parts,key=parts.get).replace('_',' ')}."
    return item
