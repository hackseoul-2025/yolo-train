import os
import cv2
import yaml
import glob
from typing import List, Dict, Any

def load_config(config_path: str) -> Dict[str, Any]:
    """YAML 설정 파일을 로드합니다."""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def get_image_paths(folder: str) -> List[str]:
    """지정된 폴더에서 모든 이미지 파일 경로를 재귀적으로 찾습니다."""
    if not os.path.isdir(folder):
        return []
    
    exts = ('*.jpg', '*.jpeg', '*.png', '*.webp', '*.avif')
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(folder, '**', ext), recursive=True))
    return files

def create_yolo_structure(base_dir: str):
    """YOLO 학습에 필요한 폴더 구조를 생성합니다."""
    for sub in ['images/train', 'images/val', 'labels/train', 'labels/val']:
        os.makedirs(os.path.join(base_dir, sub), exist_ok=True)

def read_image(image_path: str):
    """이미지 파일을 읽어 OpenCV 이미지 객체로 반환합니다."""
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"Warning: Could not read image {image_path}")
        return None
    
    # PNG 파일 등 알파 채널이 있는 경우 분리
    if img.shape[2] == 4:
        bgr = img[:, :, :3]
        alpha = img[:, :, 3]
        return bgr, alpha
    
    return img, None
