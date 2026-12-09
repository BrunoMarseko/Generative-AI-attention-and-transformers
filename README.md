# Generative AI Homework 4

## Attention Mechanisms and Transformers

This repository contains two Jupyter notebooks exploring **attention mechanisms** and **transformer language models**. The first notebook implements attention with NumPy while retaining the ability to train a PyTorch question answering model. The second notebook uses **EleutherAI Pythia 160M** to investigate tokenization, text generation, and zero shot sentiment classification.

## Contents

| Notebook | Topic | Main objective |
| --- | --- | --- |
| [`411221351_1.ipynb`](411221351_1.ipynb) | NumPy attention | Replace the PyTorch attention calculation with NumPy matrix operations and reproduce the original results. |
| [`411221351_2.ipynb`](411221351_2.ipynb) | Transformers | Combine temperature, top k, and top p sampling, then classify sentiment using dynamically encoded tokens. |

## Question 1: NumPy Attention

The question answering model keeps its PyTorch embedding, projection, and output layers. Attention itself is computed with NumPy:

1. Calculate query and key similarity scores with matrix multiplication.
2. Convert the scores into attention weights using softmax.
3. Compute the context vector as a weighted combination of value vectors.
4. Pass gradients through the NumPy computation using a custom backward implementation so the model remains trainable.

The notebook compares both the attention output and input gradients against an equivalent PyTorch calculation before training.

### Results

The equivalence check passed, and training completed for **100 epochs**.

| Check | Result |
| --- | --- |
| NumPy output and gradients agree with PyTorch | Pass |
| Query projection weights update during training | Yes |
| Final training loss | 0.0003 |
| “What is the color of the sky?” | `blue` (correct) |
| “What do cats like?” | `attention` (correct) |

These results are from the executed notebook and the two examples provided in the original exercise.

## Question 2: Transformers

The second notebook loads [`EleutherAI/pythia-160m`](https://huggingface.co/EleutherAI/pythia-160m), a causal language model with approximately **162 million parameters**.

### Task 1: Customized text generation

The function `generate_custom_text(prompt, temperature, top_k, top_p)` applies all three decoding controls together. Both experiments use:

> Scalable data pipelines are essential for

| Experiment | Temperature | Top k | Top p |
| --- | ---: | ---: | ---: |
| 1 | 0.8 | 20 | 0.85 |
| 2 | 1.3 | 8 | 0.92 |

The first generated continuation begins with a sentence about large data sets before drifting into an academic discussion of algorithms. The second discusses datasets and data processing more consistently. Both outputs are saved in the notebook.

Because several sampling settings change at once, differences between the two continuations cannot be attributed to temperature alone.

### Task 2: Sentiment classification

The notebook uses the lecturer's question and answer prompt structure to compare `positive` and `negative`. Rather than copying fixed token IDs, it obtains label token IDs through `tokenizer.encode()` using the **Pythia tokenizer**.

The observed token IDs for the labels, including their leading spaces, are:

```text
positive: [2762]
negative: [4016]
```

Results for the three supplied reviews:

| Review | Expected sentiment | Predicted sentiment | Relative positive probability |
| --- | --- | --- | ---: |
| Positive story review | Positive | Positive | 0.8176 |
| Negative dialogue and pacing review | Negative | Positive | 0.6225 |
| Sarcastic negative review | Negative | Positive | 0.6225 |

The model correctly classified **1 out of 3 reviews**. The two label probabilities are normalized relative scores, **not calibrated confidence estimates**. This experiment illustrates a limitation of using a small, general purpose causal language model for zero shot sentiment classification. Predictions have not been manually adjusted.

## Environment and setup

The notebooks were executed in **Ubuntu 24.04 through WSL2** using Python 3.12, PyTorch 2.14.1 with CUDA 13.0 support, and an NVIDIA GeForce RTX 5060 Laptop GPU.

Create a virtual environment and install the dependencies:

```bash
python3 -m venv ~/hw4env
source ~/hw4env/bin/activate

python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
python -m pip install numpy transformers ipykernel ipywidgets
```

Register the kernel in Jupyter or VS Code:

```bash
python -m ipykernel install --user --name hw4env --display-name "Python (HW4 CUDA)"
```

Then open the notebooks in order and run their cells from top to bottom. Question 2 downloads model files from Hugging Face on first use, so an internet connection is required. CPU execution is also possible but slower for text generation.

The reported results were obtained in the executed notebooks. Sampling can produce different text when random seeds or library versions change.

## References

* The course provided question answering and transformer example notebooks.
* [EleutherAI Pythia 160M model](https://huggingface.co/EleutherAI/pythia-160m)
* [PyTorch](https://pytorch.org/)
* [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
