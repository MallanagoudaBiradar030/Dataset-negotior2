from app.services.task_understanding import understand
from app.services.recommendation import rank
from app.models.schemas import DatasetRecord

def test_understand_diabetes():
    a=understand("predict diabetes using machine learning")
    assert a.domain=="diabetes"
    assert a.task_type in {"classification","regression"}

def test_rank_and_score():
    a=understand("iris flower classification")
    good=DatasetRecord(id="uci:53",provider="UCI",name="Iris",description="Iris plant species classification",url="https://archive.ics.uci.edu/dataset/53/iris")
    weak=DatasetRecord(id="openml:2",provider="OpenML",name="Credit data",description="bank credit")
    result=rank([weak,good],a)
    assert result[0].name=="Iris"
    assert 0 <= result[0].compatibility_score <= 100
    assert set(result[0].scores)=={"task_relevance","semantic_similarity","feature_compatibility","domain_relevance","metadata_completeness"}

def test_deduplication():
    a=understand("iris")
    x=DatasetRecord(id="uci:1",provider="UCI",name="Iris",url="https://example.org/iris")
    y=DatasetRecord(id="uci:2",provider="UCI",name="Iris copy",url="https://example.org/iris")
    assert len(rank([x,y],a))==1
