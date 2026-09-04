"""Minimal inference example for EGRA-Net."""
import argparse
import numpy as np
import torch
from PIL import Image
from egra_net import EGRANet


def load_image(path, size=352):
    img = Image.open(path).convert('RGB').resize((size, size), Image.BILINEAR)
    x = np.asarray(img, np.float32) / 255.0
    return torch.from_numpy(x.transpose(2, 0, 1))[None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image', required=True)
    ap.add_argument('--weights', default=None, help='path to a trained checkpoint (.pth)')
    ap.add_argument('--size', type=int, default=352)
    ap.add_argument('--out', default='mask.png')
    a = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = EGRANet(pretrained=a.weights is None).to(device)
    if a.weights:
        sd = torch.load(a.weights, map_location='cpu')
        model.load_state_dict(sd.get('state_dict', sd))
    model.eval()

    x = load_image(a.image, a.size).to(device)
    prob = model.predict(x)[0, 0].cpu().numpy()
    Image.fromarray((prob > 0.5).astype('uint8') * 255).save(a.out)
    print('saved', a.out)


if __name__ == '__main__':
    main()
