from pathlib import Path

from mind_recsys.data import FeatureStore, load_behaviors, load_news, tokenize


def test_mind_parsing_and_feature_store(tmp_path: Path):
    news_path = tmp_path / "news.tsv"
    news_path.write_text("N1\tnews\tlocal\tA Test Headline\tabstract\turl\t[]\t[]\n", encoding="utf-8")
    behavior_path = tmp_path / "behaviors.tsv"
    behavior_path.write_text("1\tU1\ttime\tN1\tN1-1 N2-0\n", encoding="utf-8")
    news = load_news(news_path)
    rows = load_behaviors(behavior_path)
    store = FeatureStore(max_title_tokens=4).fit(news, min_frequency=1)
    assert tokenize("A Test!") == ["a", "test"]
    assert rows[0].labels == (1, 0)
    assert store.titles.shape == (1, 4)
    assert store.history_indices(["missing", "N1"], 10) == [0]
