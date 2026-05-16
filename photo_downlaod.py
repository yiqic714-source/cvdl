import os
from io import BytesIO

import requests
from PIL import Image
from PIL import ImageFile
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None


def download_image(url, path):
    headers = {
        'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }
    response = requests.get(url, headers=headers, timeout=20)
    response.raise_for_status()
    image = Image.open(BytesIO(response.content)).convert('RGB')
    image.save(path, format='JPEG', quality=95)


def ensure_images(df, image_dir):
    missing = []
    for _, row in df.iterrows():
        path = os.path.join(image_dir, f"{row.photo_id}.jpg")
        if not os.path.exists(path):
            missing.append((row.photo_image_url, path))
    if not missing:
        return
    for url, path in tqdm(missing, desc='Downloading images'):
        try:
            download_image(url, path)
        except Exception as exc:
            print(f'Failed to download {url}: {exc}')
            if os.path.exists(path):
                os.remove(path)
    print(f'Downloaded {len(missing)} images to {image_dir}')

    # 输出图片数量和第一张/最后一张的像素尺寸
    image_files = sorted([f for f in os.listdir(image_dir) if f.endswith('.jpg')])
    total_images = len(image_files)
    print(f'Total images in {image_dir}: {total_images}')

    if total_images > 0:
        first_path = os.path.join(image_dir, image_files[0])
        last_path = os.path.join(image_dir, image_files[-1])
        with Image.open(first_path) as img:
            first_size = img.size  # (width, height)
        with Image.open(last_path) as img:
            last_size = img.size
        print(f'First image ({image_files[0]}): {first_size[0]}x{first_size[1]}')
        print(f'Last image  ({image_files[-1]}): {last_size[0]}x{last_size[1]}')
