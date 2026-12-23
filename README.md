# StarCoder2-3B for Hindi, Kannada and Tamil

A QLoRA fine-tune of [StarCoder2-3B](https://huggingface.co/bigcode/starcoder2-3b) that takes coding questions in Hindi, Kannada or Tamil and replies in the same language. Code stays in English.

- Adapter: https://huggingface.co/Rexy73/starcoder2-indic-adapter
- Demo: _add link_

## Data
Tasks come from [CodeAlpaca-20k](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k). Gemini translated each instruction and wrote a short explanation in the target language. The original code was kept unchanged. Samples not in the target script and duplicate instructions were removed.

The training set has 8,281 examples (2,622 Hindi, 2,715 Kannada, 2,944 Tamil), with 60 held out for validation.

## Training
| Setting | Value |
|---|---|
| Method | QLoRA (4-bit NF4) |
| LoRA rank / alpha / dropout | 32 / 64 / 0.05 |
| Epochs | 2 |
| Learning rate | 1e-4 (cosine) |
| Effective batch size | 32 |
| Max length | 1024 tokens (on a T4) |

Training took about 3.9 hours (518 steps). Validation loss fell from 0.538 at step 100 to 0.449 at the end.

![Loss curve](results/loss_curve.png)

## Evaluation
1. **Language:** share of each explanation written in the target script.
2. **Code correctness:** pass@1 on 30 HumanEval problems, described in English, Hindi, Kannada and Tamil, for both base and fine-tuned models.

## Results

### Replies in the right language
Average share of each explanation written in the target script (6 prompts per language).

| Language | Base | Fine-tuned | Replies at 0.5 or more (base → fine-tuned) |
|---|---|---|---|
| Hindi | 0.14 | 0.91 | 1/6 → 6/6 |
| Kannada | 0.00 | 0.96 | 0/6 → 6/6 |
| Tamil | 0.00 | 0.91 | 0/6 → 6/6 |

This measures the language used, not whether the answer is correct.

### Code correctness (pass@1, 30 HumanEval problems, 95% Wilson interval)
| Prompt | Base | Fine-tuned |
|---|---|---|
| English (instruction) | 17% (7-34) | 73% (56-86) |
| Hindi (instruction) | 37% (22-54) | 70% (52-83) |
| Kannada (instruction) | 13% (5-30) | 70% (52-83) |
| Tamil (instruction) | 47% (30-64) | 63% (46-78) |
| English (raw completion) | 90% (74-97) | 80% (63-90) |

![Base vs fine-tuned pass@1](results/humaneval_indic_chart.png)

**Reading these numbers**
- The base model was not trained to follow the `### Instruction` template, as its low English instruction score shows. The gains reflect learning this format as well as the languages, not better coding ability.
- On plain English completion, which suits the base model, the fine-tuned model scored lower (80% vs 90%, 3 problems broken, none fixed). The sample is small and the intervals overlap.

## Limitations
- Explanations and code can be wrong. For example, a MATLAB matrix multiplication prompt returned a function that finds the larger of two numbers.
- Some training targets put English prose inside code blocks, and the model sometimes copies this.
- Training data and evaluation task descriptions were AI-translated and may contain errors.
- Single instructions only, not multi-turn chat.
- The code evaluation is small (30 problems).

## Notebooks
Raw outputs are in `results/`.

| File | Purpose |
|---|---|
| `01_data_prep_colab.ipynb` | Data download, translation, cleaning (also has a Colab training path) |
| `02_finetune_kaggle.ipynb` | Training on Kaggle |
| `03_compare_language.ipynb` | Base vs fine-tuned, language check |
| `04_eval_code_correctness.ipynb` | HumanEval check |
| `05_chatbot_demo.ipynb` | Gradio demo comparing base and fine-tuned |
| `space/` | Hugging Face Space: chat app for the fine-tuned model |

## Licences
The base model is under BigCode OpenRAIL-M. Check the dataset's terms before reusing the adapter commercially.
