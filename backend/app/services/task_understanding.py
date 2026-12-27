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
TASKS = [("recommendation", ["recommend", "rating", "collaborative filtering"]), ("forecasting", ["forecast", "future", "time series", "weather"]), ("regression", ["predict", "price", "score", "temperature", "regression"]), ("classification", ["classify", "classification", "diagnosis", "species", "diabetes", "iris"])]
def understand(query: str) -> TaskAnalysis:
    q = query.lower()
    domain = next((k for k in ALIASES if k in q), "general")
    expanded = [query]
    for key, terms in ALIASES.items():
        if key in q: expanded.extend(terms)
    task = next((name for name, words in TASKS if any(w in q for w in words)), "general")
    target = {"diabetes":"diabetes diagnosis","house price":"house price","iris":"species","student":"performance or score","weather":"weather variable","movie":"user-item rating"}.get(domain)
    words = re.findall(r"[a-z0-9]+", q)
    stop={"the","and","for","using","want","build","model","machine","learning","project","predict","prediction","to","a","an","of"}
    keywords=list(dict.fromkeys(w for w in words if len(w)>2 and w not in stop))
    return TaskAnalysis(original_query=query, task_type=task, domain=domain, keywords=keywords, expanded_queries=list(dict.fromkeys(expanded))[:8], expected_target=target)
