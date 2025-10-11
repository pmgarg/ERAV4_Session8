# custom_transforms.py
import random
import numpy as np
from PIL import Image
from torchvision import transforms

class CutoutTransform:
    def __init__(self, n_holes=1, length=16, fill_value=None):
        self.n_holes = n_holes
        self.length = length
        self.fill_value = fill_value

    def __call__(self, img):
        was_pil = isinstance(img, Image.Image)
        if was_pil:
            img = np.array(img)

        h, w = img.shape[:2]
        if self.fill_value is None:
            self.fill_value = [125, 122, 113]  # fallback

        for _ in range(self.n_holes):
            y = np.random.randint(h)
            x = np.random.randint(w)
            y1 = max(0, y - self.length // 2); y2 = min(h, y + self.length // 2)
            x1 = max(0, x - self.length // 2); x2 = min(w, x + self.length // 2)
            img[y1:y2, x1:x2] = self.fill_value

        return Image.fromarray(img) if was_pil else img


class ShiftScaleRotate:
    def __init__(self, shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5):
        self.shift_limit = shift_limit
        self.scale_limit = scale_limit
        self.rotate_limit = rotate_limit
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img

        angle = random.uniform(-self.rotate_limit, self.rotate_limit)
        scale = random.uniform(1 - self.scale_limit, 1 + self.scale_limit)

        if isinstance(img, Image.Image):
            w, h = img.size
            max_dx = self.shift_limit * w
            max_dy = self.shift_limit * h
            dx = int(random.uniform(-max_dx, max_dx))
            dy = int(random.uniform(-max_dy, max_dy))

            img = transforms.functional.affine(
                img,
                angle=angle,
                translate=(dx, dy),
                scale=scale,
                shear=0
            )
        return img
