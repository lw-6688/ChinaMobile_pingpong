"""Continue the incumbent while retaining its original cumulative drift bound."""
from pathlib import Path
import hashlib, json, random, time
import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import mobilenet_v3_small

PREVIOUS = Path('/participant/small_changes_round10')
ROOT = Path('/participant/small_changes_round11')
DATA = PREVIOUS / 'scene_source'
MEAN = np.array([.485, .456, .406], np.float32)
STD = np.array([.229, .224, .225], np.float32)
SELECTED = ('features.12.0.weight', 'classifier.3.weight', 'classifier.3.bias')
MILESTONES = (20, 40)


class Frames(Dataset):
    def __init__(self, rows, augment):
        self.rows, self.augment = rows, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = cv2.imread(str(DATA / 'frames' / row['file']))
        assert image is not None
        image = cv2.resize(image, (224, 126))[:, :, ::-1].astype(np.float32) / 255.
        if self.augment:
            image = np.clip(image * random.uniform(.95, 1.05), 0, 1)
            if random.random() < .5:
                image = image[:, ::-1]
        normalized = np.ascontiguousarray(((image - MEAN) / STD).transpose(2, 0, 1))
        return torch.from_numpy(normalized), int(row['label'])


def make_model():
    model = mobilenet_v3_small(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
    return model


class Export(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        return self.model(images).softmax(1)


def evaluate(model, loader):
    model.eval()
    probabilities, labels = [], []
    with torch.inference_mode():
        for images, truth in loader:
            images = images.cuda(non_blocking=True)
            both = torch.cat([images, images.flip(-1)])
            output = model(both).float().softmax(1)[:, 0]
            size = len(images)
            probabilities.extend(((output[:size] + output[size:]) / 2).cpu().tolist())
            labels.extend(truth.tolist())
    probability, truth = np.array(probabilities), np.array(labels)
    threshold = float(np.quantile(probability[truth == 1], .99))
    report = {'threshold': threshold, 'non_game_correct': int(np.sum(probability[truth == 0] > threshold)), 'game_correct': int(np.sum(probability[truth == 1] <= threshold)), 'non_game_recall': float(np.mean(probability[truth == 0] > threshold)), 'game_recall': float(np.mean(probability[truth == 1] <= threshold))}
    return report, probability, truth


def main():
    ROOT.mkdir(exist_ok=True)
    assert not (ROOT / 'training_report.json').exists(), 'Preserve completed trials; use a new stage for another run.'
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    random.seed(2031)
    np.random.seed(2031)
    torch.manual_seed(2031)
    assert torch.cuda.device_count() == 2
    # Real computation on each device catches stale CUDA enumeration.
    for device in range(2):
        actual = float((torch.arange(16, device=f'cuda:{device}', dtype=torch.float32) ** 2).sum())
        assert actual == 1240.
        print('CUDA_COMPUTE_VERIFIED', device, actual, flush=True)
    split = json.loads((PREVIOUS / 'training_split.json').read_text(encoding='utf-8'))
    mapping = {row['video_id']: row['split'] for row in split['videos']}
    rows = json.loads((DATA / 'labels.json').read_text(encoding='utf-8'))
    train = [row for row in rows if mapping[row['video_id']] == 'train']
    val = [row for row in rows if mapping[row['video_id']] == 'val']
    assert len(train) == 8400 and len(val) == 1800
    assert not {row['video_id'].rsplit('_seg', 1)[0] for row in train} & {row['video_id'].rsplit('_seg', 1)[0] for row in val}
    anchor = torch.load(PREVIOUS / 'scene_original_best.pt', map_location='cpu')['model']
    incumbent_path = PREVIOUS / 'scene_finetune/candidate.pt'
    assert hashlib.sha256(incumbent_path.read_bytes()).hexdigest() == 'c31a9bf5a2993d564fcb647f74e5e75b464924714e43df5d303d40f2b1a59b51'
    incumbent = torch.load(incumbent_path, map_location='cpu')['model']
    model = make_model()
    model.load_state_dict(incumbent)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in SELECTED)
    for name, value in model.state_dict().items():
        if name not in SELECTED:
            assert torch.equal(value, anchor[name]), name
    model.cuda()
    parallel = nn.DataParallel(model, device_ids=[0, 1]).eval()
    loaders = [DataLoader(Frames(items, augment), batch_size=96, shuffle=augment, num_workers=4, pin_memory=True, persistent_workers=True) for items, augment in ((train, True), (val, False))]
    baseline, probability0, labels = evaluate(parallel, loaders[1])
    with np.load(PREVIOUS / 'scene_finetune/held_out_probabilities.npz') as reference:
        assert np.array_equal(labels, reference['labels'])
        difference = float(np.max(np.abs(probability0 - reference['updated'])))
    assert difference < 1e-4, difference
    assert baseline['non_game_correct'] == 201 and baseline['game_correct'] == 1573
    print('SOURCE_INCUMBENT', json.dumps(baseline), flush=True)
    counts = np.bincount([int(row['label']) for row in train], minlength=2)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(len(train) / (2 * counts), device='cuda', dtype=torch.float32))
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=5e-6, weight_decay=0.)
    gpu_anchors = {name: anchor[name].cuda() for name in SELECTED}
    snapshots, losses = {}, []
    start = time.monotonic()
    for step, (images, truth) in enumerate(loaders[0], start=1):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(parallel(images.cuda(non_blocking=True)), truth.cuda(non_blocking=True))
        loss.backward()
        torch.nn.utils.clip_grad_norm_([parameter for parameter in model.parameters() if parameter.requires_grad], 1.)
        optimizer.step()
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name not in SELECTED:
                    continue
                original = gpu_anchors[name]
                delta = parameter - original
                limit = .005 * max(float(torch.linalg.vector_norm(original)), 1e-3)
                norm = float(torch.linalg.vector_norm(delta))
                if norm > limit:
                    parameter.copy_(original + delta * (limit / norm))
        losses.append(float(loss))
        if step % 10 == 0:
            print('BOUNDED_CONTINUATION', step, float(loss), flush=True)
        if step in MILESTONES:
            snapshots[step] = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        if step >= max(MILESTONES):
            break
    assert set(snapshots) == set(MILESTONES)
    import onnxruntime as ort
    reports = {}
    # Both milestones were fixed before consulting public validation results.
    for step in MILESTONES:
        model.load_state_dict(snapshots[step])
        updated, probability, truth = evaluate(parallel, loaders[1])
        assert np.array_equal(labels, truth)
        drift, frozen = {}, 0
        for name, value in snapshots[step].items():
            if name in SELECTED:
                ratio = float(torch.linalg.vector_norm(value - anchor[name]) / max(float(torch.linalg.vector_norm(anchor[name])), 1e-3))
                assert ratio <= .005001
                drift[name] = ratio
            else:
                assert torch.equal(value, anchor[name]), name
                frozen += 1
        output = ROOT / f'scene_extra{step}'
        output.mkdir(exist_ok=False)
        cpu = make_model().eval()
        cpu.load_state_dict(snapshots[step])
        torch.save({'model': snapshots[step], 'baseline': baseline, 'source_validation': updated, 'learning_rate': 5e-6, 'additional_updates': step, 'cumulative_updates': 40 + step, 'parameter_drift_from_original': drift, 'source': 'Official training games only; validation games disjoint; public unused.'}, output / 'candidate.pt')
        wrapper, sample = Export(cpu).eval(), torch.randn(1, 3, 126, 224)
        torch.onnx.export(wrapper, sample, str(output / 'clf.onnx'), input_names=['input'], output_names=['probabilities'], opset_version=17)
        ort_options = ort.SessionOptions()
        ort_options.intra_op_num_threads = 4
        session = ort.InferenceSession(str(output / 'clf.onnx'), sess_options=ort_options, providers=['CPUExecutionProvider'])
        with torch.inference_mode():
            expected = wrapper(sample).numpy()
        actual = session.run(None, {'input': sample.numpy()})[0]
        assert np.allclose(expected, actual, atol=1e-5, rtol=1e-4)
        report = {'architecture_unchanged': True, 'seed': 2031, 'learning_rate': 5e-6, 'additional_updates': step, 'cumulative_updates': 40 + step, 'selected_parameters': list(SELECTED), 'parameter_drift_from_original': drift, 'max_cumulative_relative_tensor_drift': max(drift.values()), 'frozen_state_tensors_unchanged': frozen, 'batch_norm_statistics_unchanged': True, 'baseline': baseline, 'source_validation': updated, 'baseline_probability_max_error': difference, 'onnx_equivalence_verified': True, 'eligible_for_full_evaluation': updated['non_game_correct'] >= baseline['non_game_correct'] and updated['game_correct'] >= baseline['game_correct'], 'onnx_sha256': hashlib.sha256((output / 'clf.onnx').read_bytes()).hexdigest(), 'checkpoint_sha256': hashlib.sha256((output / 'candidate.pt').read_bytes()).hexdigest()}
        np.savez_compressed(output / 'held_out_probabilities.npz', baseline=probability0, updated=probability, labels=labels)
        (output / 'training_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        reports[str(step)] = report
        print('CONTINUATION_CANDIDATE', json.dumps(report), flush=True)
    report = {'source': '8400 official training frames; 1800 validation frames from six disjoint games; public unused', 'predeclared_milestones': list(MILESTONES), 'original_anchor_retained': True, 'incumbent_checkpoint_sha256': hashlib.sha256(incumbent_path.read_bytes()).hexdigest(), 'training_and_export_seconds': time.monotonic() - start, 'losses': losses, 'candidates': reports}
    (ROOT / 'training_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('ROUND11_CONTINUATION_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
