"""Fine-tune the V6 ball heatmap model on source-disjoint official training data."""

import argparse
from collections import deque
import json
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import numpy_helper
from onnx2torch import convert
from onnx2torch.onnx_graph import OnnxGraph
import torch
from torch.nn import functional as F


CONDITIONS = ('clean', 'dim', 'blur', 'compression')


def load_samples(directory):
    plan = json.loads((directory / 'source.json').read_text(encoding='utf-8'))
    if {row['group'] for row in plan if row['split'] == 'train'} & {
        row['group'] for row in plan if row['split'] == 'val'
    }:
        raise ValueError('Training and validation video groups overlap')
    samples = {'train': [], 'val': []}
    for row in plan:
        centers = {int(f): xy if xy is not None else (-1000, -1000)
                   for f, xy in row['centers'].items()}
        eligible = [i for i in range(1, row['frames'] - 1)
                    if all(i + offset in centers for offset in (-1, 0, 1))]
        if not eligible:
            continue
        size = min(len(eligible), 12)
        picks = {eligible[i] for i in np.linspace(0, len(eligible) - 1, size, dtype=int)}
        recent = deque(maxlen=3)
        cap = cv2.VideoCapture(str(directory / row['video']))
        for index in range(row['frames']):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {index} of {row['video']}")
            recent.append(image[..., ::-1])
            if index - 1 in picks:
                samples[row['split']].append((np.stack(recent),
                                              [centers[i] for i in range(index - 2, index + 1)]))
        cap.release()
    return samples


def load_model(path):
    graph = onnx.load(path)
    names = {}
    for name, node in OnnxGraph(graph.graph).nodes.items():
        if node.operation_type == 'Conv':
            names.update({f'{name}.{attr}': value
                          for attr, value in zip(('weight', 'bias'), node.input_values[1:])})
    if graph.graph.node[-1].op_type != 'Sigmoid':
        raise ValueError('Expected heatmap output with sigmoid')
    graph.graph.output[0].name = graph.graph.node[-1].input[0]
    del graph.graph.node[-1]
    net = convert(graph)
    parameters = dict(net.named_parameters())
    if parameters.keys() != names.keys():
        raise ValueError('ONNX initializer mapping is incomplete')
    initializers = {item.name: numpy_helper.to_array(item) for item in graph.graph.initializer}
    for key, tensor in parameters.items():
        np.testing.assert_array_equal(tensor.detach().numpy(), initializers[names[key]])
    return net, names


def export(path, target, model, names):
    graph = onnx.load(path)
    learned = {names[key]: tensor.detach().cpu().numpy() for key, tensor in model.named_parameters()
               if tensor.requires_grad}
    for initializer in graph.graph.initializer:
        if initializer.name in learned:
            name = initializer.name
            initializer.CopyFrom(numpy_helper.from_array(learned.pop(name), name))
    if learned:
        raise ValueError(f'Unexported parameters: {sorted(learned)}')
    onnx.checker.check_model(graph)
    onnx.save(graph, target)


def images_and_centers(rows, condition, rng=None):
    pixels = np.stack([item[0] for item in rows])
    centers = np.asarray([item[1] for item in rows], dtype=np.float32)
    if rng is not None and rng.random() < .5:
        pixels = pixels[..., ::-1, :].copy()
        centers[..., 0] = np.where(centers[..., 0] >= 0, 511 - centers[..., 0], centers[..., 0])
    clean = torch.from_numpy(pixels).cuda().permute(0, 1, 4, 2, 3).float().mul_(1 / 255)
    if condition == 'dim':
        gain = .62 if rng is None else float(rng.uniform(.50, .83))
        altered = clean * gain
    elif condition == 'blur':
        kernel = (1, 5) if rng is None or rng.random() < .7 else (5, 1)
        altered = F.avg_pool2d(clean.flatten(0, 1), kernel, stride=1,
                               padding=(kernel[0] // 2, kernel[1] // 2),
                               count_include_pad=False).reshape_as(clean)
    elif condition == 'compression':
        quality = 43 if rng is None else int(rng.integers(32, 68))
        encoded = []
        for frame in pixels.reshape(-1, 288, 512, 3):
            ok, compressed = cv2.imencode('.jpg', frame[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
            if not ok:
                raise RuntimeError('JPEG augmentation failed')
            encoded.append(cv2.imdecode(compressed, cv2.IMREAD_COLOR)[..., ::-1])
        altered = torch.from_numpy(np.stack(encoded).reshape(pixels.shape)).cuda().permute(
            0, 1, 4, 2, 3,
        ).float().mul_(1 / 255)
    else:
        altered = clean
    mean = clean.new_tensor([.485, .456, .406]).view(1, 1, 3, 1, 1)
    std = clean.new_tensor([.229, .224, .225]).view_as(mean)

    def normalize(image):
        return ((image - mean) / std).flatten(1, 2).contiguous(memory_format=torch.channels_last)

    return normalize(clean), normalize(altered), torch.from_numpy(centers).cuda()


@torch.no_grad()
def evaluate(model, rows, batch):
    scores = {}
    for condition in CONDITIONS:
        counts = torch.zeros(3, dtype=torch.int64, device='cuda')
        for index in range(0, len(rows), batch):
            _, images, centers = images_and_centers(rows[index:index + batch], condition)
            with torch.cuda.amp.autocast():
                heat = model(images).float().sigmoid()
            # Score the middle channel using the same spatial tolerance as V6.
            peak, index = heat[:, 1].flatten(1).max(1)
            predicted = peak >= .75
            known = centers[:, 1, 0] >= 0
            point = torch.stack((index % 512, index // 512), dim=-1)
            hit = predicted & known & ((point - centers[:, 1]).norm(dim=-1) <= 50 * 512 / 1920)
            counts += torch.stack((hit.sum(), (predicted & ~hit).sum(), (known & ~hit).sum()))
        tp, fp, fn = map(int, counts.tolist())
        scores[condition] = {'tp': tp, 'fp': fp, 'fn': fn, 'f1': 2 * tp / max(2 * tp + fp + fn, 1)}
    return scores


def train(args):
    cv2.setNumThreads(1)
    torch.manual_seed(20261210)
    rng = np.random.default_rng(20261210)
    rows = load_samples(args.data)
    print('sample windows', {key: len(value) for key, value in rows.items()}, flush=True)
    student, names = load_model(args.model)
    teacher, _ = load_model(args.model)
    student = student.cuda().to(memory_format=torch.channels_last).eval().requires_grad_(False)
    teacher = teacher.cuda().to(memory_format=torch.channels_last).eval().requires_grad_(False)
    tail = list(student.named_parameters())[-12:]
    for _, parameter in tail:
        parameter.requires_grad_(True)
    print('trainable tensors:', [name for name, _ in tail], flush=True)
    optimizer = torch.optim.AdamW([p for _, p in tail], lr=3e-5, weight_decay=0)
    scaler = torch.cuda.amp.GradScaler(init_scale=1024)
    base = evaluate(teacher, rows['val'], args.batch)
    print('frozen baseline', json.dumps(base), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    x = torch.arange(512, device='cuda').view(1, 1, 1, -1)
    y = torch.arange(288, device='cuda').view(1, 1, -1, 1)
    results = {'baseline': base, 'checkpoints': {}}
    updates = 0
    for step in range(1, 241):
        indices = rng.choice(len(rows['train']), size=args.batch, replace=False)
        condition = CONDITIONS[int(rng.integers(len(CONDITIONS)))]
        clean, images, centers = images_and_centers([rows['train'][i] for i in indices], condition, rng)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast():
            with torch.no_grad():
                target = teacher(clean).float().sigmoid()
            logits = student(images).float()
        squared_distance = (x - centers[..., 0, None, None]).square() + (
            y - centers[..., 1, None, None]
        ).square()
        visible = centers[..., 0] >= 0
        local_peak = (logits - .40 * squared_distance).flatten(2).amax(dim=-1)
        center_loss = (F.softplus(2.2 - local_peak) * visible).sum() / visible.sum().clamp_min(1)
        squared_change = (logits.sigmoid() - target).square()
        salient = target * (squared_distance > 16)
        distillation = (squared_change * salient).sum() / salient.sum().clamp_min(1)
        loss = .3 * center_loss + 2 * distillation + 8 * squared_change.mean()
        if args.hard_negatives:
            # Penalize the most confident competing peak. The exclusion radius
            # around a labeled ball matches the validation localization tolerance.
            negative = logits.masked_fill(squared_distance <= (50 * 512 / 1920) ** 2, -100)
            false_peak_loss = F.softplus(negative.flatten(2).amax(dim=-1) - .5).mean()
            loss = loss + .35 * false_peak_loss
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        gradient = torch.nn.utils.clip_grad_norm_([p for _, p in tail], 1.)
        updates += int(torch.isfinite(gradient))
        scaler.step(optimizer)
        scaler.update()
        if step % 40 == 0:
            print(f'step {step} {condition}: loss={loss.item():.5f}', flush=True)
        if step in (80, 240):
            if updates < step * .9:
                raise RuntimeError(f'Only {updates}/{step} finite gradient updates')
            metrics = evaluate(student, rows['val'], args.batch)
            export(args.model, args.output / f'ball-{step}.onnx', student, names)
            results['checkpoints'][str(step)] = metrics
            print(f'checkpoint {step}', json.dumps(metrics), flush=True)
            (args.output / 'source_scores.json').write_text(json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'model', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--batch', type=int, default=6)
    parser.add_argument('--hard-negatives', action='store_true')
    train(parser.parse_args())
