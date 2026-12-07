"""Qwen3-VL image-list encoder. No frame sampling or unrecorded resize."""

import hashlib
import time

import numpy as np
from PIL import Image


def build_inputs(paths, text, processor, labels):
    images = [Image.open(p).convert("RGB") for p in paths]
    if len(images) != len(labels):
        raise ValueError("Observation labels mismatch")
    content = [{"type": "text", "text": text}]
    for image, label in zip(images, labels):
        if image.height % 32 or image.width % 32:
            raise ValueError("Evidence image not patch aligned")
        content.extend([{"type": "text", "text": label}, {"type": "image"}])
    formatted = processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[formatted], images=images, do_resize=False, return_tensors="pt")
    p = processor.image_processor
    if (p.patch_size, p.merge_size, p.temporal_patch_size) != (16, 2, 2):
        raise RuntimeError("Unsupported image architecture")
    grid = inputs["image_grid_thw"].tolist()
    expected = [[1, im.height // 16, im.width // 16] for im in images]
    if grid != expected:
        raise RuntimeError("Processor altered evidence dimensions/order")
    receipt = {
        "image_grid_thw": grid,
        "resize": False,
        "rgb_sha256": [hashlib.sha256(np.asarray(im).tobytes()).hexdigest() for im in images],
        "pixel_values_sha256": hashlib.sha256(inputs["pixel_values"].cpu().numpy().tobytes()).hexdigest(),
        "input_ids_sha256": hashlib.sha256(inputs["input_ids"].cpu().numpy().tobytes()).hexdigest(),
        "input_tokens": int(inputs["input_ids"].shape[-1]),
        "labels": labels,
        "image_paths": [str(p) for p in paths],
    }
    return inputs, receipt


def infer(paths, text, labels, model, processor, limit):
    import torch

    started = time.time()
    inputs, receipt = build_inputs(paths, text, processor, labels)
    inputs = inputs.to(model.device)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=limit, do_sample=False)
    raw = processor.batch_decode(
        out[:, inputs["input_ids"].shape[-1] :], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    receipt.update(
        output_tokens=int(out.shape[-1] - inputs["input_ids"].shape[-1]),
        elapsed_sec=time.time() - started,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
    )
    receipt["hit_output_token_limit"] = receipt["output_tokens"] >= limit
    return raw, receipt
