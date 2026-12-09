"""RoboPoint box annotations and the BridgeVLA object heatmap targets."""

import ast
import json
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset

from bridgevla.mvt.utils import generate_hm_from_pt


_REGION_PROMPT = 'Please provide the bounding box coordinate of the region this sentence describes: '
_BOX_LIST_FORMAT = (
    ' Format the result as a list of tuples, i.e. [(x1, y1, w1, h1), (x2, y2, w2, h2), ...], '
    'where x and y are the normalized pixel locations of the object centers, and w and h are the '
    'normalized object widths and heights. All values of x, y, w, and h should be between 0 and 1.'
)


def masked_mean(heatmaps):
    """Average the positive values from each box at each pixel."""
    support = (heatmaps != 0).sum(dim=0, keepdim=True)
    return heatmaps.sum(dim=0, keepdim=True) / support.clamp_min(1)


def masked_softmax(heatmap, eps=1e-8):
    support = heatmap != 0
    mass = heatmap.exp() * support
    return mass / (mass.sum(dim=(1, 2), keepdim=True) + eps)


def convert_xyxy_to_cxcywh(bbox):
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def object_heatmap_target(raw_label, flag, image_size):
    """Return a [1,H,W] probability target using the original box-center recipe."""
    decoded = ast.literal_eval(raw_label)
    boxes = torch.as_tensor(decoded, dtype=torch.float32)
    if flag == 'detection_1' and boxes.shape == (4,):
        cx, cy, _, _ = convert_xyxy_to_cxcywh(decoded)
        centers = boxes.new_tensor([[cx, cy]])
    elif flag == 'detection_2' and boxes.ndim == 2 and boxes.shape[1] == 4 and len(boxes):
        centers = boxes[:, :2]
    else:
        raise ValueError(f'Invalid RoboPoint {flag} box shape {tuple(boxes.shape)}')
    if not torch.isfinite(boxes).all():
        raise ValueError('RoboPoint boxes must be finite')

    heatmaps = generate_hm_from_pt(centers * image_size, image_size, sigma=2, thres_sigma_times=3)
    target = heatmaps if flag == 'detection_1' else masked_softmax(masked_mean(heatmaps))
    if not target.any():
        raise ValueError('RoboPoint boxes have no heatmap support inside the image')
    return target


class RoboPointDataset(Dataset):
    """Use the region boxes and box lists from the original detection JSON."""

    def __init__(self, image_folder, json_detection_path, res=224):
        self.samples = []
        self.image_folder = Path(image_folder)
        self.res = res
        if json_detection_path is not None:
            with Path(json_detection_path).open(encoding='utf-8') as stream:
                records = json.load(stream)
            self.samples = self.initial_samples_detection(records)

    def __len__(self):
        return len(self.samples)

    def initial_samples_detection(self, records):
        samples = []
        for record in records:
            conversations = record['conversations']
            if len(conversations) % 2:
                raise ValueError(f'Unpaired RoboPoint conversation for {record["image"]}')
            for prompt, answer in zip(conversations[::2], conversations[1::2]):
                raw_label = answer['value'].strip()
                if not raw_label.startswith('[') or not raw_label.endswith(']'):
                    continue
                try:
                    boxes = ast.literal_eval(raw_label)
                except (SyntaxError, ValueError):
                    continue
                if not isinstance(boxes, list) or not boxes:
                    continue
                text = prompt['value']
                if _REGION_PROMPT in text:
                    text, flag = text.replace(_REGION_PROMPT, ''), 'detection_1'
                elif _BOX_LIST_FORMAT in text:
                    text, flag = text.replace(_BOX_LIST_FORMAT, ''), 'detection_2'
                else:
                    raise ValueError(f'Unknown RoboPoint box prompt for {record["image"]}')
                samples.append(dict(text=text, image_path=self.image_folder / record['image'],
                                    raw_label=raw_label, flag=flag))
        return samples

    def __getitem__(self, index):
        sample = self.samples[index]
        with Image.open(sample['image_path']) as image:
            rgb = image.convert('RGB')
        return dict(text=sample['text'].replace('<image>\n', ''), image=rgb,
                    raw_label=sample['raw_label'], flag=sample['flag'])
