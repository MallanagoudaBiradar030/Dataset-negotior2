import re
from app.models.schemas import TaskAnalysis

ALIASES = {
 "diabetes": ["diabetes", "blood glucose", "medical diagnosis", "disease prediction"],
 "house price": ["house price", "housing price", "real estate", "property value"],
 "iris": ["iris", "flower species", "plant classification"],
 "student": ["student performance", "education", "academic achievement", "exam score"],
 "weather": ["weather", "meteorology", "temperature", "rainfall", "climate"],
 "movie": ["movie recommendation", "film recommendation", "ratings", "collaborative filtering"],
}
def understand(query: str) -> TaskAnalysis:
    q = query.lower()
    domain = next((k for k in ALIASES if k in q), "general")
    expanded = [query]
    for key, terms in ALIASES.items():
        if key in q: expanded.extend(terms)
    if any(w in q for w in ["recommend", "rating", "collaborative filtering"]):
        task = "recommendation"
    elif any(w in q for w in ["forecast", "time series", "weather"]):
        task = "forecasting"
    elif any(w in q for w in ["classify", "classification", "diagnosis", "species", "diabetes", "iris"]):
        task = "classification"
    elif any(w in q for w in ["predict", "price", "score", "temperature", "regression"]):
        task = "regression"
    else:
        task = "general"
    target = {"diabetes":"diabetes diagnosis","house price":"house price","iris":"species","student":"performance or score","weather":"weather variable","movie":"user-item rating"}.get(domain)
    words = re.findall(r"[a-z0-9]+", q)
    stop={"the","and","for","using","want","build","model","machine","learning","project","predict","prediction","to","a","an","of"}
    keywords=list(dict.fromkeys(w for w in words if len(w)>2 and w not in stop))
    return TaskAnalysis(original_query=query, task_type=task, domain=domain, keywords=keywords, expanded_queries=list(dict.fromkeys(expanded))[:8], expected_target=target)
