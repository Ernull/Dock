import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

MODEL_DIR = "/comfyui/models/segformer_clothes"
_PROCESSOR = None
_MODEL = None


def _load_segformer():
    global _PROCESSOR, _MODEL
    if _PROCESSOR is None or _MODEL is None:
        source = MODEL_DIR if os.path.isdir(MODEL_DIR) else "mattmdjaga/segformer_b2_clothes"
        _PROCESSOR = AutoImageProcessor.from_pretrained(source)
        _MODEL = AutoModelForSemanticSegmentation.from_pretrained(source)
        _MODEL.eval()
    return _PROCESSOR, _MODEL


class AutoClothesMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mode": (["full_clothes", "upper_only", "lower_only"], {"default": "full_clothes"}),
                "expand_px": ("INT", {"default": 16, "min": 0, "max": 80, "step": 1}),
                "blur_px": ("INT", {"default": 6, "min": 0, "max": 50, "step": 1}),
                "protect_face": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "protect_face_dilate": ("INT", {"default": 0, "min": 0, "max": 20, "step": 1}),
            },
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "segment"
    CATEGORY = "mask"

    def segment(
        self,
        image,
        mode="full_clothes",
        expand_px=16,
        blur_px=6,
        protect_face=True,
        protect_face_dilate=0,
    ):
        processor, model = _load_segformer()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        if mode == "upper_only":
            target_ids = [4, 7, 17]          # Upper-clothes, Dress, Scarf
        elif mode == "lower_only":
            target_ids = [5, 6, 8]           # Skirt, Pants, Belt
        else:
            target_ids = [4, 5, 6, 7, 8, 17] # تمام لباس‌ها

        protect_ids = [2, 3, 11]             # Hair, Sunglasses, Face

        masks = []
        for i in range(image.shape[0]):
            arr = (image[i].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            pil_img = Image.fromarray(arr)
            h, w = arr.shape[:2]

            inputs = processor(images=pil_img, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = model(**inputs).logits

            upsampled = F.interpolate(
                logits, size=(h, w), mode="bilinear", align_corners=False
            )
            seg = upsampled.argmax(dim=1)[0].cpu().numpy()

            cloth_mask = np.isin(seg, target_ids).astype(np.uint8) * 255

            if expand_px > 0:
                k = expand_px * 2 + 1
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                cloth_mask = cv2.dilate(cloth_mask, kernel, iterations=1)

            if protect_face:
                face_mask = np.isin(seg, protect_ids).astype(np.uint8) * 255
                if protect_face_dilate > 0:
                    fk = protect_face_dilate * 2 + 1
                    fkernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (fk, fk))
                    face_mask = cv2.dilate(face_mask, fkernel, iterations=1)
                cloth_mask[face_mask > 0] = 0

            mask_f = cloth_mask.astype(np.float32) / 255.0
            if blur_px > 0:
                bk = blur_px * 2 + 1
                mask_f = cv2.GaussianBlur(mask_f, (bk, bk), 0)
                mask_f = np.clip(mask_f, 0.0, 1.0)

            masks.append(torch.from_numpy(mask_f))

        return (torch.stack(masks, dim=0),)


class SoftMaskBlend:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "original": ("IMAGE",),
                "generated": ("IMAGE",),
                "mask": ("MASK",),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "blend"
    CATEGORY = "image"

    def blend(self, original, generated, mask):
        gen = generated.to(original.device)
        m = mask.to(original.device)
        if gen.shape[1:3] != original.shape[1:3]:
            gen = F.interpolate(
                gen.permute(0, 3, 1, 2),
                size=(original.shape[1], original.shape[2]),
                mode="bilinear",
                align_corners=False,
            ).permute(0, 2, 3, 1)
        if m.shape[1:3] != original.shape[1:3]:
            m = F.interpolate(
                m.unsqueeze(1),
                size=(original.shape[1], original.shape[2]),
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)
        m = m.unsqueeze(-1).clamp(0.0, 1.0)
        out = original * (1.0 - m) + gen * m
        return (out.clamp(0.0, 1.0),)


NODE_CLASS_MAPPINGS = {
    "AutoClothesMask": AutoClothesMask,
    "SoftMaskBlend": SoftMaskBlend,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AutoClothesMask": "Auto Clothes Mask (SegFormer)",
    "SoftMaskBlend": "Soft Mask Blend",
}
