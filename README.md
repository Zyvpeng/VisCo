# VisCo

This directory reorganizes the working LoRA + KV-cache implementation without
changing its model, training, or decoding behavior.

## Layout

- `model/visco_llava.py`: LLaVA 1.5 model exposed as `VisCo_LLaVA`.
- `model/visco_qwen2.py`: Qwen2-VL model exposed as `VisCo_Qwen2`.
- `train/`: one training entry point per model family.
- `inference/`: case and MME entry points for both model families.
- `utils/preprocess.py`: dataset mapping, tokenization, collators, and training helpers.
- `utils/lora.py` and `utils/callbacks.py`: supporting utilities from the original project.

Run entry points from `/home/ypzheng/VLM_ICAE` so that the `VisCo` package is
available on Python's import path. Existing command-line arguments and checkpoint
loading behavior are retained from the original scripts.
