import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from cnn_train import (ExposureDataset, build_model, evaluate,
                       parse_exposure_time, parse_float, prepare_dataset)


def main():
    parser = argparse.ArgumentParser(description='Test trained models on test set')
    parser.add_argument('--csv', default='unsplash_dataset/photos.csv000', help='Path to metadata CSV file')
    parser.add_argument('--image-dir', default='unsplash_dataset/images', help='Directory for cached images')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--model', choices=['customcnn', 'resnet18'], default='customcnn', help='Model architecture')
    parser.add_argument('--base-channels', type=int, default=32, help='Base channel count for custom CNN')
    parser.add_argument('--num-blocks', type=int, default=4, help='Number of convolutional blocks for custom CNN')
    parser.add_argument('--num-workers', type=int, default=32, help='Number of DataLoader workers')
    parser.add_argument('--subsample-ratio', type=float, default=1.0,
                        help='Subsample ratio (must match training)')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)

    # 重新准备数据集（与训练时相同的流程），只取 test_df
    _, _, test_df = prepare_dataset(
        args.csv, args.image_dir,
        random_seed=args.seed,
        subsample_ratio=args.subsample_ratio,
    )

    # 测试集 transform（不做数据增强）
    eval_transform = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 定义要测试的 target
    targets = [
        ('exp_rank', 'exp_rank'),
        ('aperture_rank', 'aperture_rank'),
        ('focal_rank', 'focal_rank'),
        # ('iso_rank', 'iso_rank'),
    ]

    print(f'\n{"="*60}')
    print('Testing all models on test set')
    print(f'{"="*60}')

    results = {}
    for target_name, target_col in targets:
        model_path = f'best_model_{target_name}.pth'
        if not os.path.exists(model_path):
            print(f'  WARNING: {model_path} not found, skipping {target_name}')
            continue

        print(f'\nTesting {target_name}...')

        test_ds = ExposureDataset(test_df, args.image_dir, target_col, transform=eval_transform)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers, pin_memory=True)

        model = build_model(
            device,
            model_name=args.model,
            base_channels=args.base_channels,
            num_blocks=args.num_blocks,
            num_classes=1,
            use_pretrained=False,
            freeze_backbone=False,
        )
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()

        test_error = evaluate(model, test_loader, device)
        results[target_name] = test_error
        print(f'  {target_name}: test MAE = {test_error:.4f}')

    print(f'\n{"="*60}')
    print('Summary:')
    for name, err in results.items():
        print(f'  {name}: test MAE = {err:.4f}')
    print(f'{"="*60}')


if __name__ == '__main__':
    main()
