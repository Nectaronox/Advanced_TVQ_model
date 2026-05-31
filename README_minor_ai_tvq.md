# Minor AI: TVQ-Based Active Learning

This folder adds a small real neural-network experiment that matches the
paper's verifier-grounded TVQ idea.

## Idea

- Question `q`: an unlabeled training sample.
- Verifier `V(q)`: the dataset label returned for that sample.
- Knowledge state `D_t`: the labeled subset accumulated so far.
- Minor AI: a small PyTorch classifier trained only on verified labels.
- TVQ score: target predictive entropy + epistemic disagreement + class-balance
  value + feature diversity - query cost.

In other words, the model does not claim labels by itself. It chooses which
sample would be most useful to ask the verifier about next.

## Files

- `minor_ai/tvq_active_learning.py`: dataset loading, models, TVQ scoring, training helpers.
- `train_minor_ai_tvq.py`: active-learning training loop and checkpoint writer.
- `train_random_active_ai.py`: random query-selection active baseline.
- `train_cnn_baseline.py`: conventional supervised CNN/MLP baseline.
- `compare_minor_ai_models.py`: one-command comparison runner.
- `test_minor_ai_tvq.py`: checkpoint evaluator and prediction exporter.
- `requirements-minor-ai.txt`: dependency notes.

## Install

If PyTorch is not installed in your local virtual environment, use the official
PyTorch install selector for the exact command:

https://pytorch.org/get-started/locally/

For a Windows RTX notebook, CUDA 12.8 wheels are usually the right starting
point:

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

## Run without downloading data

The default synthetic spiral dataset is generated locally:

```powershell
.\.venv\Scripts\python.exe train_minor_ai_tvq.py --dataset synthetic --rounds 3 --epochs-per-round 8 --policy tvq
.\.venv\Scripts\python.exe test_minor_ai_tvq.py --checkpoint minor_ai_results\checkpoint_best.pt
```

Outputs:

- `minor_ai_results/active_history.csv`
- `minor_ai_results/query_log.csv`
- `minor_ai_results/active_history.png`
- `minor_ai_results/checkpoint_best.pt`
- `minor_ai_results/test_eval/test_metrics.json`
- `minor_ai_results/test_eval/test_predictions.csv`

## Use free public datasets

The scripts also support datasets exposed by `torchvision.datasets`:

```powershell
.\.venv\Scripts\python.exe train_minor_ai_tvq.py --dataset mnist --download --rounds 5 --epochs-per-round 3 --query-size 128 --amp
.\.venv\Scripts\python.exe train_minor_ai_tvq.py --dataset fashionmnist --download --rounds 5 --epochs-per-round 3 --query-size 128 --amp
.\.venv\Scripts\python.exe train_minor_ai_tvq.py --dataset cifar10 --download --rounds 8 --epochs-per-round 5 --query-size 256 --amp
```

Good first experiment on 16 GB VRAM:

```powershell
.\.venv\Scripts\python.exe train_minor_ai_tvq.py --dataset mnist --download --policy tvq --rounds 6 --initial-per-class 10 --query-size 128 --score-pool-size 4096 --mc-passes 8 --epochs-per-round 3 --batch-size 256 --amp
```

Compare against a random verifier-query policy:

```powershell
.\.venv\Scripts\python.exe train_minor_ai_tvq.py --dataset mnist --download --policy random --output minor_ai_results_random --rounds 6 --initial-per-class 10 --query-size 128 --epochs-per-round 3 --batch-size 256 --amp
```

The comparison question is whether TVQ reaches a given test accuracy with fewer
verified labels than random sampling.

For a conventional full-label CNN baseline:

```powershell
.\.venv\Scripts\python.exe train_cnn_baseline.py --dataset mnist --download --epochs 5 --batch-size 256 --output minor_ai_results_mnist_cnn_full --device auto --amp
```

For a one-command comparison:

```powershell
.\.venv\Scripts\python.exe compare_minor_ai_models.py --dataset mnist --download --rounds 6 --initial-per-class 10 --query-size 128 --epochs-per-round 10 --cnn-epochs 5 --batch-size 256 --output minor_ai_compare_mnist --device auto --amp
```
