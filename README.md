# Consumer Complaint Intelligence System

An NLP project for understanding, searching, and classifying consumer financial complaints using the Consumer Financial Protection Bureau (CFPB) complaint dataset.

The repository includes data-loading and preprocessing workflows, NLTK and Word2Vec experiments, semantic search, and parameter-efficient LLM fine-tuning with LoRA.

## Project Summary

The project fine-tunes `Qwen/Qwen2.5-1.5B-Instruct` to perform two tasks:

- classify a complaint into a CFPB complaint category;
- identify the associated financial product or service.

The fine-tuned model produced 63.33% preliminary semantic accuracy on 60 unseen examples, compared with 26.67% for the base model.

## Repository Structure

| Path | Description |
|---|---|
| `data/clean_data.csv` | Cleaned CFPB complaint data used by the notebooks |
| `notebooks/01_data_loading_and_preprocessing.ipynb` | Downloads and prepares the source dataset |
| `notebooks/02_data_preprocessing_NLTK.ipynb` | Text cleaning and NLTK preprocessing |
| `notebooks/03_gensim_Word2Vec.ipynb` | Word2Vec embeddings |
| `notebooks/04_Semantic_Search.ipynb` | Semantic-search experiments |
| `notebooks/05_fine_tunning.ipynb` | Instruction dataset creation, LoRA fine-tuning, and evaluation |
| `models/cbow_word2vec.model` | Saved CBOW Word2Vec model |
| `models/sg_word2vec.model` | Saved skip-gram Word2Vec model |
| `requirements.txt` | Python dependencies |

No standalone web or API application is currently included. The notebooks provide the interactive application/demo interface for preprocessing, search, training, evaluation, and inference.

## Preprocessing and Training Notebooks

Run the notebooks in numerical order:

1. `01_data_loading_and_preprocessing.ipynb` — load the CFPB source data and create `data/clean_data.csv`.
2. `02_data_preprocessing_NLTK.ipynb` — normalize complaint text and prepare it for NLP experiments.
3. `03_gensim_Word2Vec.ipynb` — train the CBOW and skip-gram Word2Vec models saved in `models/`.
4. `04_Semantic_Search.ipynb` — test complaint similarity and semantic retrieval.
5. `05_fine_tunning.ipynb` — create instruction examples, fine-tune the Qwen model with LoRA, save the adapter, and evaluate it.

The fine-tuning notebook supports both Google Colab and a local Jupyter environment. It detects the Colab data path and otherwise uses `../data/clean_data.csv`.

## Reproducible Setup

The fine-tuning workflow is GPU-oriented. NVIDIA CUDA is recommended; 4-bit loading with `bitsandbytes` is the notebook's default.

### Python environment

```bash
git clone https://github.com/aliturab99/nlp-cunsumer-complaint-intellignece-system.git
cd nlp-cunsumer-complaint-intellignece-system

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install jupyter
python -m ipykernel install --user --name consumer-complaint-nlp
```

On Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install jupyter
python -m ipykernel install --user --name consumer-complaint-nlp
```

Start Jupyter from the repository root:

```bash
jupyter lab
```

Select the `consumer-complaint-nlp` kernel and run the notebooks in order.

### Google Colab

The training notebook can be run in Google Colab with a GPU runtime:

1. Open `notebooks/05_fine_tunning.ipynb` in Colab.
2. Choose **Runtime → Change runtime type → GPU**.
3. Upload or mount `data/clean_data.csv`, or update `colab_data_file_path` if needed.
4. Install dependencies and run all cells.

For Colab testing, the notebook's existing Hugging Face download setup will be used. Set `HF_TOKEN` for authenticated or gated model downloads when required:

```python
import os
os.environ["HF_TOKEN"] = "YOUR_HUGGING_FACE_TOKEN"
```

Do not commit a token to the repository or notebook.

## Dataset

Source: Consumer Financial Protection Bureau (CFPB) Consumer Complaint Database.

- Original cleaned dataset: 6,316 unique complaints
- Stratified instruction subset: 300 complaints
- Instruction examples: 600

| Split | Original complaints | Instruction examples |
|---|---:|---:|
| Training | 240 | 480 |
| Validation | 30 | 60 |
| Testing | 30 | 60 |
| Total | 300 | 600 |

The original complaints were split before instruction expansion so that no complaint could appear in more than one split.

Two instruction templates were generated:

- complaint category classification;
- financial product identification.

## Base Model and LoRA Fine-Tuning

| Setting | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Architecture | Qwen2 causal language model |
| Fine-tuning | LoRA |
| Quantization | 4-bit NF4 |
| LoRA rank | 16 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Trainable parameters | 18,464,768 (1.182%) |
| Epochs | 3 |
| Learning rate | 0.0002 |
| Batch size per device | 2 |
| Gradient accumulation | 4 |
| Effective batch size | 8 |
| Maximum sequence length | 1,024 |
| Optimizer steps | 180 |
| Gradient checkpointing | Enabled |

## Training Results

| Epoch | Training Loss | Validation Loss |
|---|---:|---:|
| 1 | 2.160170 | 2.266423 |
| 2 | 2.051289 | 2.291139 |
| 3 | 1.737316 | 2.394326 |

Training loss decreased while validation loss increased, indicating possible overfitting.

## Evaluation Results

| Metric | Base Model | Fine-tuned Model |
|---|---:|---:|
| Exact-match accuracy | 0.00% | 61.67% |
| Semantic/alias accuracy | 26.67% | 63.33% |

### Category Classification

- Base semantic accuracy: 26.67%
- Fine-tuned semantic accuracy: 70.00%
- Fine-tuned exact-match accuracy: 70.00%

### Product Identification

- Base semantic accuracy: 26.67%
- Fine-tuned semantic accuracy: 56.67%
- Fine-tuned exact-match accuracy: 53.33%

Evaluation used 60 unseen instruction examples. Semantic matching used custom alias rules and should be interpreted as a preliminary metric, not human evaluation.

## Saved Model and Access

The training notebook saves the LoRA adapter and tokenizer under:

```text
./consumer_complaint_lora_final
```

It saves files including:

- `adapter_model.safetensors`
- `adapter_config.json`
- `tokenizer.json`
- `tokenizer_config.json`

The adapter is not currently checked into this repository. Generate it by running `notebooks/05_fine_tunning.ipynb`, or place a copy of a compatible adapter in `consumer_complaint_lora_final/`.

To publish the adapter, create a Hugging Face model repository and upload the saved directory:

```bash
huggingface-cli login
huggingface-cli upload YOUR_USERNAME/consumer-complaint-lora ./consumer_complaint_lora_final
```

The adapter always requires `Qwen/Qwen2.5-1.5B-Instruct` as the base model.

## Application / Inference Demo

There is currently no separate application source file. Use the following Python snippet as the model demo, or run the final inference cells in `notebooks/05_fine_tunning.ipynb`.

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

base_model_id = "Qwen/Qwen2.5-1.5B-Instruct"
adapter_path = "./consumer_complaint_lora_final"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(base_model_id)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    quantization_config=bnb_config,
    device_map="auto",
)
model = PeftModel.from_pretrained(base_model, adapter_path)
model.eval()

complaint = "My credit card issuer charged an unauthorized fee and did not respond to my dispute."

prompt = f"""Classify the complaint and identify the financial product.

Complaint: {complaint}

Return the CFPB category and financial product.
"""

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    output = model.generate(
        **inputs,
        max_new_tokens=128,
        do_sample=False,
        temperature=0.0,
    )

print(tokenizer.decode(output[0], skip_special_tokens=True))
```

If the adapter is hosted on Hugging Face, replace `adapter_path` with the adapter repository ID, for example:

```python
adapter_path = "YOUR_USERNAME/consumer-complaint-lora"
model = PeftModel.from_pretrained(base_model, adapter_path)
```

## Limitations

- The evaluation set contains only 60 examples.
- The instruction dataset was derived from 300 original complaints.
- Only two instruction templates were used.
- Increasing validation loss suggests overfitting.
- Product identification remains less accurate than category classification.
- Alias-based semantic matching may produce false positives.
- The model may not generalize to complaint categories outside the training data.
- The fine-tuning notebook requires a CUDA-capable environment for the default 4-bit setup.

## Conclusion

The Qwen2.5-1.5B model was fine-tuned using LoRA for consumer financial complaint classification and product identification. The fine-tuned model achieved 63.33% preliminary semantic accuracy compared with 26.67% for the base model.

The experiment demonstrates that parameter-efficient fine-tuning can improve domain-specific response behavior using a relatively small instruction dataset.
