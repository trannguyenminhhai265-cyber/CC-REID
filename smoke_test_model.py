"""Smoke test for a backbone/config combination.

Builds the model/classifiers exactly like main.py does, then runs a forward +
backward pass on ONE small random batch. No real dataset is needed (identity/
clothes labels are randomly faked), so this is a fast way to check that:
  - the backbone builds and its pretrained weights (if any) load OK
  - the backbone's output shape matches MODEL.FEATURE_DIM
  - the identity/clothes classifier heads and a loss/backward pass all wire up

This only checks CORRECTNESS (does it run, are shapes right) on random data —
it says nothing about which config gives better re-id accuracy. Comparing
accuracy requires real training + evaluation on an actual dataset.

Usage:
    python smoke_test_model.py
    python smoke_test_model.py --cfg configs/res50_cels_cal.yaml
    python smoke_test_model.py --cfg configs/hybrid_cnn_vit_add_cels_cal.yaml --opts MODEL.FEATURE_DIM 4864
"""
import argparse

import torch
import torch.nn.functional as F

from configs.default_img import get_img_config
from models import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', default='configs/hybrid_cnn_vit_add_cels_cal.yaml')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--opts', nargs='*', default=[],
                        help='override config values, e.g. --opts MODEL.FEATURE_DIM 4864')
    args = parser.parse_args()

    cfg_args = argparse.Namespace(
        cfg=args.cfg, root=None, output=None, resume=None,
        eval=False, tag=None, dataset='ltcc', gpu='0', amp=False,
    )
    config = get_img_config(cfg_args)
    if args.opts:
        config.defrost()
        config.merge_from_list(args.opts)
        config.freeze()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Building '{config.MODEL.NAME}' on {device}... input={config.DATA.HEIGHT}x{config.DATA.WIDTH}")

    num_identities, num_clothes = 10, 20
    model, classifier, clothes_classifier = build_model(config, num_identities, num_clothes)
    model, classifier, clothes_classifier = (
        model.to(device), classifier.to(device), clothes_classifier.to(device))

    x = torch.randn(args.batch_size, 3, config.DATA.HEIGHT, config.DATA.WIDTH, device=device)
    pids = torch.randint(0, num_identities, (args.batch_size,), device=device)
    clothes_ids = torch.randint(0, num_clothes, (args.batch_size,), device=device)

    model.train()
    feat = model(x)
    print("feature shape:", tuple(feat.shape), f"(expected: ({args.batch_size}, {config.MODEL.FEATURE_DIM}))")
    assert feat.shape == (args.batch_size, config.MODEL.FEATURE_DIM), "backbone output does not match MODEL.FEATURE_DIM"

    id_logits = classifier(feat)
    cloth_logits = clothes_classifier(feat)
    print("identity logits shape:", tuple(id_logits.shape))
    print("clothes logits shape:", tuple(cloth_logits.shape))

    loss = F.cross_entropy(id_logits, pids) + F.cross_entropy(cloth_logits, clothes_ids)
    loss.backward()
    n_grad = sum(p.grad is not None for p in model.parameters())
    n_total = sum(1 for _ in model.parameters())
    print(f"backward OK. grads populated on {n_grad}/{n_total} backbone parameters. loss={loss.item():.4f}")
    print("SMOKE TEST PASSED")


if __name__ == '__main__':
    main()
