import argparse
import math
import os
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from photo_downlaod import ensure_images


def parse_exposure_time(value):
    if not isinstance(value, str):
        return None
    value = value.strip().strip('"').strip("'")
    value = value.replace('s', '').replace('"', '').replace("'", '')
    if value == '' or value.lower() in {'nan', 'none'}:
        return None
    if '/' in value:
        parts = value.split('/')
        if len(parts) != 2:
            return None
        numerator, denominator = parts
        if denominator == '0':
            return None
        else:
            return float(numerator) / float(denominator)
    else:
        try:
            return float(value)
        except ValueError:
            return None


def parse_float(value):
    """Try to parse a string as float; return None on failure."""
    if not isinstance(value, str):
        return None
    value = value.strip().strip('"').strip("'")
    if value == '' or value.lower() in {'nan', 'none'}:
        return None
    try:
        return float(value)
    except ValueError:
        return None


class ExposureDataset(Dataset):
    def __init__(self, df, image_dir, target_col, transform=None):
        self.df = df.reset_index(drop=True)
        self.image_dir = image_dir
        self.target_col = target_col
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_path = os.path.join(self.image_dir, f"{row.photo_id}.jpg")
        with Image.open(image_path) as image:
            image = image.convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        target = torch.tensor([row[self.target_col]], dtype=torch.float32)
        return image, target


def prepare_dataset(csv_path, image_dir, random_seed=42, subsample_ratio=None):
    df = pd.read_csv(csv_path, sep='\t', dtype=str, na_values=['', 'NA', 'nan'], keep_default_na=False)
    df = df[df['exif_exposure_time'].notna() & df['photo_image_url'].notna()].copy()

    # --- 解析曝光时间、光圈、焦距、ISO ---
    df['exposure_seconds'] = df['exif_exposure_time'].map(parse_exposure_time)
    df = df[df['exposure_seconds'].notna() & (df['exposure_seconds'] > 0)].copy()
    df['aperture'] = df['exif_aperture_value'].map(parse_float)
    df['focal_length'] = df['exif_focal_length'].map(parse_float)
    df['iso'] = df['exif_iso'].map(parse_float)

    # --- 丢弃缺失任何目标字段的行（先 dropna 再 rank，避免 NaN 导致 astype(int) 报错） ---
    target_cols = ['exposure_seconds', 'aperture', 'focal_length', 'iso']
    df = df.dropna(subset=target_cols).copy()

    # --- 计算档位 rank（dense rank） ---
    df['exp_rank'] = df['exposure_seconds'].rank(method='dense').astype(int)
    df['aperture_rank'] = df['aperture'].rank(method='dense').astype(int)
    df['focal_rank'] = df['focal_length'].rank(method='dense').astype(int)
    df['iso_rank'] = df['iso'].rank(method='dense').astype(int)
    print(f'exp ranks: {df["exp_rank"].nunique()}, '
          f'Aperture ranks: {df["aperture_rank"].nunique()}, '
          f'Focal length ranks: {df["focal_rank"].nunique()}, '
          f'ISO ranks: {df["iso_rank"].nunique()}')

    # 按比例子采样，用于快速跑通流程
    if subsample_ratio is not None and subsample_ratio < 1.0:
        df = df.sample(frac=subsample_ratio, random_state=random_seed).reset_index(drop=True)
        print(f'Subsampled to {len(df)} examples (ratio={subsample_ratio})')

    # 随机打乱后按 80% / 10% / 10% 划分 train / val / test
    df = df.sample(frac=1, random_state=random_seed).reset_index(drop=True)
    n = len(df)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)
    train_df = df[:train_end].reset_index(drop=True)
    val_df = df[train_end:val_end].reset_index(drop=True)
    test_df = df[val_end:].reset_index(drop=True)

    print('total examples:', n)
    print('train examples:', len(train_df))
    print('val examples:', len(val_df))
    print('test examples:', len(test_df))

    os.makedirs(image_dir, exist_ok=True)
    return train_df, val_df, test_df


class CustomCNN(nn.Module):
    def __init__(self, base_channels=32, num_blocks=4, num_classes=1):
        super().__init__()
        layers = []
        in_channels = 3
        out_channels = base_channels
        for i in range(num_blocks):
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            in_channels = out_channels
            out_channels = min(out_channels * 2, 512)
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(in_channels, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def build_model(device, model_name='customcnn', base_channels=32, num_blocks=4, num_classes=1, use_pretrained=False, freeze_backbone=False):
    if model_name == 'resnet18':
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if use_pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        if freeze_backbone:
            for name, param in model.named_parameters():
                if 'fc' not in name:
                    param.requires_grad = False
    else:
        model = CustomCNN(base_channels=base_channels, num_blocks=num_blocks, num_classes=num_classes)
    return model.to(device)


def train_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    total_loss = 0.0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        preds = model(images)
        loss = loss_fn(preds, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


def evaluate(model, loader, device):
    model.eval()
    total_abs = 0.0
    total_samples = 0
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            preds = model(images)
            total_abs += torch.abs(preds - targets).sum().item()
            total_samples += images.size(0)
    return total_abs / total_samples


def train_one_target(target_name, target_col, train_df, val_df, test_df, image_dir, args, device):
    """为单个 target 训练一个模型，保存最佳模型权重"""
    print(f'\n{"="*60}')
    print(f'Training for target: {target_name} (column: {target_col})')
    print(f'{"="*60}')

    # 训练集：带数据增强（先 resize 到 256，再随机增强后 crop 到 224）
    train_transform = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(hue=0.05),
        transforms.RandomRotation(5),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    # 验证集：不做数据增强
    eval_transform = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = ExposureDataset(train_df, image_dir, target_col, transform=train_transform)
    val_ds = ExposureDataset(val_df, image_dir, target_col, transform=eval_transform)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = build_model(
        device,
        model_name=args.model,
        base_channels=args.base_channels,
        num_blocks=args.num_blocks,
        num_classes=1,
        use_pretrained=args.use_pretrained,
        freeze_backbone=args.freeze_backbone,
    )
    if args.optimizer == 'adam':
        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.learning_rate)
    else:
        optimizer = torch.optim.SGD(filter(lambda p: p.requires_grad, model.parameters()), lr=args.learning_rate, momentum=0.9)
    loss_fn = nn.MSELoss() if args.loss == 'mse' else nn.L1Loss()

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2
    )

    best_val = float('inf')
    epochs_no_improve = 0
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, loss_fn, device)
        val_error = evaluate(model, val_loader, device)
        print(f'  Epoch {epoch}/{args.epochs}  train_loss={train_loss:.4f}  val_error={val_error:.4f}')

        scheduler.step(val_error)

        if val_error < best_val:
            best_val = val_error
            epochs_no_improve = 0
            torch.save(model.state_dict(), f'best_model_{target_name}.pth')
            print(f'  -> Saved best_model_{target_name}.pth (val_error={val_error:.4f})')
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.early_stopping_patience:
                print(f'  Early stopping triggered after {epoch} epochs')
                break

    print(f'  Best val_error for {target_name}: {best_val:.4f}')


def main():
    parser = argparse.ArgumentParser(description='Train models to predict exposure parameters from image')
    parser.add_argument('--csv', default='unsplash_dataset/photos.csv000', help='Path to metadata CSV file')
    parser.add_argument('--image-dir', default='unsplash_dataset/images', help='Directory for cached images')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--model', choices=['customcnn', 'resnet18'], default='customcnn', help='Model architecture to use')
    parser.add_argument('--base-channels', type=int, default=32, help='Base channel count for custom CNN')
    parser.add_argument('--num-blocks', type=int, default=4, help='Number of convolutional blocks for custom CNN')
    parser.add_argument('--use-pretrained', action='store_true', help='Use pretrained weights for ResNet18')
    parser.add_argument('--freeze-backbone', action='store_true', help='Freeze ResNet backbone weights when using ResNet18')
    parser.add_argument('--optimizer', choices=['adam', 'sgd'], default='adam', help='Optimizer to use')
    parser.add_argument('--loss', choices=['mse', 'mae'], default='mse', help='Loss function to use')
    parser.add_argument('--early-stopping-patience', type=int, default=2, help='Early stopping patience (epochs)')
    parser.add_argument('--num-workers', type=int, default=64, help='Number of DataLoader workers')
    parser.add_argument('--subsample-ratio', type=float, default=1.0,
                        help='Subsample ratio (e.g. 0.05) to quickly test the pipeline')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)
    print('Model:', args.model, 'base_channels:', args.base_channels, 'num_blocks:', args.num_blocks)
    print('Optimizer:', args.optimizer, 'Loss:', args.loss, 'use_pretrained:', args.use_pretrained, 'freeze_backbone:', args.freeze_backbone)

    train_df, val_df, test_df = prepare_dataset(
        args.csv, args.image_dir,
        random_seed=args.seed,
        subsample_ratio=args.subsample_ratio,
    )
    ensure_images(pd.concat([train_df, val_df, test_df], ignore_index=True), args.image_dir)

    # 定义要预测的 target
    targets = [
        ('exp_rank', 'exp_rank'),
        ('aperture_rank', 'aperture_rank'),
        ('focal_rank', 'focal_rank'),
        # ('iso_rank', 'iso_rank'),
    ]

    for target_name, target_col in targets:
        train_one_target(target_name, target_col, train_df, val_df, test_df, args.image_dir, args, device)

    print(f'\n{"="*60}')
    print('Training complete! All models saved.')
    print(f'{"="*60}')


if __name__ == '__main__':
    main()
