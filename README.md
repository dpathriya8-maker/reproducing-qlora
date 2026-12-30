![GPU memory used by full fine-tuning, LoRA and QLoRA](docs/cover.png)

# Reproducing QLoRA on a Small Model

Compares three ways to fine-tune a language model: full fine-tuning, LoRA and QLoRA. Course project for CHL7201, IIT Delhi.

**Result: LoRA and QLoRA used about 69% less GPU memory than full fine-tuning, with almost the same accuracy.**

`PyTorch` · `Hugging Face PEFT` · `bitsandbytes`

![Memory, time and accuracy for the three methods](reports/bars.png)

## The project on one page

<a href="docs/poster.png"><img src="docs/poster.png" width="480" alt="Poster: the problem, what I built and the result. LoRA and QLoRA use about 69% less GPU memory than full training"></a>

## The idea

Fine-tuning changes every number in a model, which needs a lot of GPU memory.

- **LoRA** freezes the model and trains small extra layers beside it.
- **QLoRA** also stores the frozen model in 4 bits per number, down from 16.

Paper: [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (Dettmers et al., NeurIPS 2023).

## Setup

| | |
|---|---|
| Model | SmolLM2-360M |
| Task | SST-2: is a film review positive or negative? |
| Data | 2,000 training and 400 test examples |
| Training | 250 steps, batch size 8, same seed for all three |
| LoRA | rank 16, alpha 32, on attention and MLP layers |
| QLoRA | NF4, double quantisation, paged AdamW |
| Hardware | One Kaggle GPU |

## Results

| Method | Peak GPU memory | Training time | Test accuracy | Test loss |
|---|---|---|---|---|
| Full fine-tuning | 6.83 GB | 117 s | 92.25% | 0.125 |
| LoRA | 2.16 GB | 77 s | 92.25% | 0.107 |
| QLoRA | **2.12 GB** | 104 s | 91.50% | **0.103** |

## What I learned

- **Accuracy is a tie.** The 0.75 point gap is 3 reviews out of 400.
- **QLoRA hardly beat LoRA on memory here.** With only 360M parameters, the model's weights are a small part of the total. Storing them in 4 bits matters much more on models with billions of parameters, which is where the paper tests it.
- **QLoRA was slower than LoRA.** The 4-bit weights must be converted back each time they are used.

## Limits

- One small model, one easy task and one seed.
- This tests the method, not the paper's main result on large models.
- Full fine-tuning used a lower learning rate (2e-5) than LoRA and QLoRA (2e-4), as is common, and ran in 32-bit weights with mixed precision.

## Run it

Open `qlora_comparison.ipynb` on Kaggle with a GPU and internet on, then choose Run All. It took about 8 minutes. All numbers come from `reports/results.json`.
