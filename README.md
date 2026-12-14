# Food Delivery Review Sentiment Classifier

A Python food delivery order system with a machine-learning model that classifies customer reviews as **negative**, **neutral**, or **positive**. Orders move through a state machine (created, confirmed, dispatched, delivered), and once an order is delivered the customer's review is classified and saved with it.

The model is trained on **1.2 million real app-store reviews** of DoorDash, Grubhub and Uber Eats.

## Results

TF-IDF (words + bigrams) with logistic regression, trained on a stratified sample of 480k reviews and tested on 120k held-out reviews:

| Metric | Score |
|---|---|
| Accuracy | **82.7%** |
| Macro F1 | 0.70 |
| F1 negative / neutral / positive | 0.87 / 0.32 / 0.90 |
| Accuracy by app (DoorDash / Grubhub / Uber Eats) | 83.2% / 81.2% / 82.7% |

![Confusion matrix](reports/confusion_matrix.png)

**What the numbers say.** Positive and negative reviews are classified well. Neutral (3-star) reviews are the hard case: they are only 6% of the data and their wording often overlaps with mildly positive or negative reviews. The model uses balanced class weights, which raises neutral recall to 58% at the cost of some precision. A transformer model such as DistilBERT would be the natural next step to improve the neutral class.

Full details are in [`reports/classification_report.txt`](reports/classification_report.txt) and [`reports/metrics.json`](reports/metrics.json).

## Data

[Food Delivery Apps (DoorDash, Grubhub & UberEats) Reviews](https://data.mendeley.com/datasets/m5jk7wzyg7/1), Mendeley Data. 1.69M Google Play reviews, 1.23M after removing duplicates and empty reviews. Labels come from the star rating: 1 to 2 stars is negative, 3 is neutral, 4 to 5 is positive.

## Project structure

```
fooddelivery/        Order system
  models.py          MenuItem, OrderItem, Order, Review
  entities.py        Customer, Restaurant, Driver
  pricing.py         Flat and percentage discounts (strategy pattern)
  delivery.py        Delivery providers and factory
  state.py           Order state machine and cancellation rules
  persistence.py     Save and load orders as JSON
  scheduler.py       Priority dispatch queue (SLA, then ETA)
sentiment/           Review classifier
  data.py            Load and label the dataset
  classifier.py      TF-IDF + logistic regression pipeline
  train.py           Train, evaluate, and write reports
tests/               pytest suite
main.py              End-to-end demo
```

## Run it

```bash
pip install -r requirements.txt
# put "Final data.csv" in data/ (see data/README.md)
python -m sentiment.train      # about a minute; writes models/ and reports/
python main.py                 # demo: order -> delivery -> review sentiment
pytest                         # run the tests
```

Example output from `main.py`:

```
Review: 'Pizza arrived hot and the driver was super friendly!' -> positive
Review: 'Food was cold and an hour late, never again.' -> negative
Review: 'It was fine, nothing special.' -> neutral
```

## Using the classifier in code

```python
from sentiment import SentimentClassifier
clf = SentimentClassifier.load("models/sentiment.joblib")
clf.predict_one("Driver got lost and my food arrived cold")  # 'negative'
```
