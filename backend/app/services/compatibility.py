import re
from difflib import SequenceMatcher
from app.models.schemas import DatasetRecord, TaskAnalysis

def _tokens(text):
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))
def score_dataset(item: DatasetRecord, analysis: TaskAnalysis) -> DatasetRecord:
    text = " ".join([item.name, item.description or "", " ".join(item.features), item.task or ""])
    qt = set(analysis.keywords) or _tokens(analysis.original_query)
    dt = _tokens(text)
    overlap = len(qt & dt) / max(1, len(qt))
    sequence = SequenceMatcher(None, " ".join(sorted(qt)), " ".join(sorted(dt))).ratio()
    semantic = min(1.0, overlap * 0.65 + sequence * 0.35)
    task_text = (item.task or "").lower()
    desc_text = (item.description or "").lower()
    if analysis.task_type == "general":
        task_hit = 0.55 + overlap * 0.45
    elif analysis.task_type in task_text:
        task_hit = 1.0
    elif analysis.task_type in desc_text:
        task_hit = 0.75
    elif overlap >= 0.25:
        task_hit = 0.55
    else:
        task_hit = 0.35
    domain_hit = 1.0 if analysis.domain != "general" and analysis.domain in text.lower() else (0.55 if overlap >= 0.25 else 0.2)
    feature_hit = 0.55 if item.features or item.features_count else 0.25
    if analysis.expected_target and item.target and _tokens(analysis.expected_target) & _tokens(item.target):
        feature_hit = 1.0
    elif item.features:
        feature_overlap = len(qt & _tokens(" ".join(item.features))) / max(1, len(qt))
        feature_hit = min(1.0, feature_hit + feature_overlap * 0.45)
    completeness = sum(v is not None and v != [] for v in [item.description,item.license,item.instances,item.features_count,item.task,item.url]) / 6
    parts={"task_relevance":round(task_hit*30,2),"semantic_similarity":round(semantic*25,2),"feature_compatibility":round(feature_hit*20,2),"domain_relevance":round(domain_hit*15,2),"metadata_completeness":round(completeness*10,2)}
    item.scores=parts
    item.compatibility_score=round(sum(parts.values()),2)
    item.explanation=f"Ranked using task, text relevance, feature availability, domain match and metadata completeness. Strongest signal: {max(parts,key=parts.get).replace('_',' ')}."
    return item
