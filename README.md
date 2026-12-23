# 26_Fall_VL_Project

## Visual object matching with spatial context

This project explores how a vision-language model can identify the same object across images while asking as few questions as possible. Our method, **DIRECT** (Directional Reasoning via Grounding Images with Checklists), uses nearby objects as visual cues.

For example, a description might mention a white cabinet beneath a painting. If several cabinets fit that description, the model can ask what sits to the left of the target. It then checks the answer against each candidate image without asking the same question again.

## How DIRECT works

An oracle sees a fixed reference image. The questioner receives a text description and examines one candidate image at a time.

1. **Parse the description.** [context_parser.py](direction_method/context_parser.py) extracts the target phrase and turns visual details into a checklist.
2. **Check the candidate.** [self_check.py](direction_method/self_check.py) compares each claim with the image. A contradiction rules out the candidate.
3. **Choose a question.** [zone_gen.py](direction_method/zone_gen.py) locates the target and selects informative directions that the checklist does not yet cover.
4. **Reuse the answer.** The questioner checks the oracle's answer against the candidate. [checklist_update.py](direction_method/checklist_update.py) saves the answer even if the candidate fails, since it describes the reference image.

[DirectionMethodQuestioner](direction_method/questioner.py) coordinates these steps and keeps the checklist across candidates within each episode.

## Setup and offline tests

Use Python 3.11 for the client. The tests use a simulated model and run without a GPU or image download.

```bash
git clone https://github.com/gyeomh/26_Fall_VL_Project.git
cd 26_Fall_VL_Project
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install retrying flask attrs gymnasium colorama accelerate transformers==4.43.1 Pillow \
    opencv-python python-dotenv qwen-vl-utils huggingface_hub google-genai openai numpy pytest
python -m pytest direction_method/tests -q
```

## Run a local experiment

The repository includes episode descriptions in [episodes_train.jsonl](episodes_train.jsonl). Image files are stored separately. Place them in `images/` at the repository root, matching the paths in the episode file.

### Start the model server

Use a separate Python environment on a CUDA machine. The default model needs a high-memory GPU (approximately 71 GB of GPU memory in the original setup).

```bash
python3.11 -m venv .venv-server
source .venv-server/bin/activate
python -m pip install 'vllm>=0.19.0' ninja
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3.6-35B-A3B-FP8 \
    --port 8002 --max-model-len 8192 --limit-mm-per-prompt.video 0 \
    --enable-prefix-caching --gpu-memory-utilization 0.85
```

Prefix caching lets the server reuse image processing across multiple checks of the same candidate.

### Evaluate one episode

In a second terminal, run these commands from the repository root. The local oracle uses the same model server as the questioner.

```bash
source .venv/bin/activate
VLM_PORT=8002 python direction_method/scripts/run_official_eval.py 0 1 \
    --oracle stub --description-type context
```

To evaluate all 167 episodes across all six description types, use `0 167` and `--description-type all`. Summarize the logs in `results/` with the following command.

```bash
python direction_method/scripts/summarize_official.py \
    --oracle-model-id Qwen/Qwen3.6-35B-A3B-FP8
```

For fresh measurements, leave the client response cache disabled (the default). Set `VLM_USE_CACHE=1` during development to replay previously computed responses.
