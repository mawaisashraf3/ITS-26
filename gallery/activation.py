"""Grad-CAM for a named detector scale without altering the saved checkpoint."""
import cv2
import numpy as np
import torch
from ultralytics import YOLO


def gradcam(checkpoint, rgb, category, *, layer=9, size=160):
    model = YOLO(str(checkpoint.path), task="detect").model.cpu().float().eval()
    height, width = rgb.shape[:2]
    scale = min(size / height, size / width)
    h, w = round(height * scale), round(width * scale)
    top, left = (size - h) // 2, (size - w) // 2
    tensor_image = np.full((size, size, 3), 114, dtype=np.uint8)
    tensor_image[top:top+h, left:left+w] = cv2.resize(rgb, (w, h))
    tensor = torch.from_numpy(tensor_image).permute(2, 0, 1)[None].float().div(255).requires_grad_()
    features = []
    handle = model.model[layer].register_forward_hook(lambda _a, _b, output: features.append(output))
    try:
        predictions = model(tensor)[0]
        score = predictions[0, 4 + category].max()
        gradients, = torch.autograd.grad(score, features[0])
        weights = gradients.mean(dim=(-2, -1), keepdim=True)
        heat = (weights * features[0]).sum(dim=1).relu()[0].detach().numpy()
        heat = cv2.resize(heat, (size, size), interpolation=cv2.INTER_LINEAR)
        heat = heat[top:top+h, left:left+w]
        heat = cv2.resize(heat, (width, height), interpolation=cv2.INTER_LINEAR)
        peak = float(heat.max())
        return heat / peak if peak else heat, float(score.detach()), peak
    finally:
        handle.remove()
