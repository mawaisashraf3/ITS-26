"""Modify a parsed YOLO graph while retaining stable outer layer indices."""
from torch import nn

from models.attention import GAM, EMAAttention
from models.optional import HaarFeature, MAFFusion, StarFeature
from models.reconstruction import SCConv
from models.slim_neck import GSConv, SlimNeck


def install(model):
    config = model.yaml
    for name, cls in (("gam", GAM), ("ema_attention", EMAAttention), ("star", StarFeature), ("wavelet", HaarFeature)):
        for index in config.get(name, []):
            layer = model.model[index]
            width = layer.cv2.conv.out_channels
            model.replace(index, nn.Sequential(layer, cls(width)))
    for index in config.get("scconv", []):
        layer = model.model[index]
        for block in layer.m:
            block.cv2 = SCConv(block.cv2.conv.out_channels)
        layer.np = sum(parameter.numel() for parameter in layer.parameters())
    for index in config.get("gsconv", []):
        conv = model.model[index].conv
        model.replace(index, GSConv(conv.in_channels, conv.out_channels, conv.kernel_size[0], conv.stride[0]))
    for index in config.get("slim_neck", []):
        layer = model.model[index]
        model.replace(index, SlimNeck(layer.cv1.conv.in_channels, layer.cv2.conv.out_channels))
    for index in config.get("maf", []):
        model.replace(index, MAFFusion(len(model.model[index].f)))
