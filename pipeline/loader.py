"""Load a local MiniCPM checkpoint into the GPU assigned to this worker."""

import os
import torch
from transformers import AutoModel


def load():
    model = AutoModel.from_pretrained(
        os.environ["MINICPM_DIR"],
        trust_remote_code=True,
        local_files_only=True,
        init_vision=True,
        init_audio=True,
        init_tts=False,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": "cuda:0"},
    ).eval()
    model.prepare_processor()
    return model
