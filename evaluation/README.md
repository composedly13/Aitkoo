# Evaluation of the activity model

`python evaluation/evaluate_model.py` (about 20 min on 2 CPU cores, needs TensorFlow) writes `results/metrics.json`
and `results/confusion.png`; `python evaluation/plot_data.py` writes `results/csi_examples.png`.

Data: the 97 recordings made on site after the sensors were moved (`ai/data/raw`): NORMAL 16 (4,756 frames),
MOVE 32 (1,463), FALL 49 (1,724); 20 frames per second, one 20-frame window per frame.

| | Windows | Accuracy | NORMAL | MOVE | FALL |
|---|---|---|---|---|---|
| Shipped model on its training recordings | 6,100 | 99.5% | 100.0% | 96.5% | 100.0% |
| Retrained, tested on unseen recordings (5-fold) | 6,100 | **87.0%** | 87.6% | 83.9% | 86.8% |
| Same, one decision per recording (majority of windows) | 97 recordings | **90.7%** | 15/16 | 27/32 | 46/49 |

Recall per class. Folds: 76.1%, 98.8%, 90.0%, 70.7%, 96.2%.

- The first row only shows that the deployed file works as deployed: the model was trained on these recordings.
  The validation accuracy of 97–99% noted during the camp came from splitting recordings into 150-frame chunks,
  so chunks of the same NORMAL recording (about two each) could be in training and validation at the same time.
- The second row is the estimate for new recordings in the same room and sensor layout: each recording is tested by
  a model that never saw it (`StratifiedGroupKFold`, 5 folds, 20 epochs, balanced class weights, seed 0).
- Not included: the NODE002 fall check (the recordings hold one sensor), other rooms or sensor positions, and other people.
  The check is meant to remove FALL decisions that the second sensor does not confirm, such as the 8% of NORMAL
  windows predicted as FALL above; its effect was not measured.
