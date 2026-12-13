import math
import cv2
import numpy as np
import torch
from PIL import Image


class SwinGradCAMPlusPlus:

    def __init__(self, model, target_layer):
        self.model = model.eval()
        self.activations = None

        self.fwd_hook = target_layer.register_forward_hook(
            self._save_activation
        )

    def _save_activation(self, module, inp, out):
        self.activations = (
            out[0] if isinstance(out, tuple) else out
        )

    def generate(
        self,
        input_tensor: torch.Tensor,
        original_face: Image.Image,
        target_class=None,
        alpha=0.40
    ):

        if input_tensor.ndim != 4 or input_tensor.size(0) != 1:
            raise ValueError("Provide one image at a time.")

        if not 0 <= alpha <= 1:
            raise ValueError("Alpha must be between 0 and 1.")

        self.activations = None

        with torch.inference_mode(False), torch.enable_grad():

            x = input_tensor.detach().clone().requires_grad_(True)

            outputs = self.model(pixel_values=x)
            logits = outputs.logits

            if target_class is None:
                target_class = logits.argmax(dim=1).item()

            if not 0 <= target_class < logits.size(1):
                raise ValueError("Invalid target class.")

            score = logits[0, target_class]

            act = self.activations

            if act is None:
                raise RuntimeError(
                    "Target layer activation not found."
                )

            grad = torch.autograd.grad(
                outputs=score,
                inputs=act
            )[0]

            act = act.detach().float()
            grad = grad.detach().float()

            self.activations = None

        # Swin Transformer token reshaping
        if act.ndim == 3:

            b, n, c = act.shape
            side = math.isqrt(n)

            if side * side != n:
                raise ValueError(
                    "Non-square token grid detected."
                )

            act = act.reshape(b, side, side, c)
            grad = grad.reshape(b, side, side, c)

        elif act.ndim != 4:
            raise ValueError("Unsupported activation shape.")

        # Expected shape: [B, H, W, C]

        # Grad-CAM++ weights
        grad_2 = grad.pow(2)
        grad_3 = grad.pow(3)

        sum_activations = act.sum(
            dim=(1, 2),
            keepdim=True
        )

        denominator = (
            2.0 * grad_2
            + sum_activations * grad_3
        )

        eps = 1e-7

        alphas = grad_2 / (denominator + eps)

        alphas = torch.where(
            grad != 0,
            alphas,
            torch.zeros_like(alphas)
        )

        weights = (
            alphas * torch.relu(grad)
        ).sum(dim=(1, 2), keepdim=True)

        # Generate activation map
        cam = (weights * act).sum(dim=-1)

        cam = torch.relu(cam)[0]
        cam = cam.cpu().numpy()

        # Normalize heatmap
        if not np.isfinite(cam).all():
            raise ValueError("Invalid heatmap values.")

        cam_min = cam.min()
        cam_max = cam.max()

        if cam_max - cam_min < 1e-12:
            raise ValueError(
                "No meaningful spatial activation found."
            )

        cam = (cam - cam_min) / (cam_max - cam_min)

        # Original face
        face_np = np.array(original_face.convert("RGB"))

        h, w = face_np.shape[:2]

        # Resize heatmap
        cam = cv2.resize(
            cam,
            (w, h),
            interpolation=cv2.INTER_LINEAR
        )

        cam = np.clip(cam, 0, 1)

        # Apply color map
        heatmap = cv2.applyColorMap(
            np.uint8(255 * cam),
            cv2.COLORMAP_JET
        )

        heatmap = cv2.cvtColor(
            heatmap,
            cv2.COLOR_BGR2RGB
        )

        # Overlay
        overlay = cv2.addWeighted(
            face_np,
            1 - alpha,
            heatmap,
            alpha,
            0
        )

        return Image.fromarray(overlay)

    def close(self):
        self.fwd_hook.remove()
        self.activations = None