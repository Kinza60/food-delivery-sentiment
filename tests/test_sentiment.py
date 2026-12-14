from sentiment import SentimentClassifier, rating_to_label
from sentiment.classifier import clean_text


def test_rating_to_label():
    assert [rating_to_label(r) for r in [1, 2, 3, 4, 5]] == [
        "negative", "negative", "neutral", "positive", "positive"]


def test_clean_text():
    assert clean_text("  GREAT   food http://x.com ") == "great food"


def test_fit_predict_save_load(tmp_path):
    texts = ["great fast delivery", "great food loved it", "terrible cold food",
             "terrible late driver", "it was ok", "food was ok"] * 3
    labels = ["positive", "positive", "negative", "negative", "neutral", "neutral"] * 3
    clf = SentimentClassifier().fit(texts, labels)
    assert clf.predict_one("great delivery") == "positive"
    path = tmp_path / "m.joblib"
    clf.save(path)
    assert SentimentClassifier.load(path).predict_one("terrible food") == "negative"
