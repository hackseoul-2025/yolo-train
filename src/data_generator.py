import os
import cv2
import random
import shutil
from tqdm import tqdm
import numpy as np
import albumentations as A
from typing import Dict, Any, List

from src.utils import get_image_paths, read_image

class DataGenerator:
    """
    YOLO 학습을 위한 데이터셋을 생성합니다.
    - 투명 배경의 객체를 배경 이미지와 합성
    - 네거티브 샘플 증강
    - Albumentations를 사용한 다양한 증강 적용
    - 최종 데이터셋을 train/val로 분할
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.dataset_dir = config['dataset_name']
        self.canvas_size = config['canvas_size']
        
        # 객체 증강 파이프라인 설정
        self.object_augmentations = self._get_augmentations('object_augmentations')
        
        # 네거티브 샘플 증강 파이프라인 설정
        self.negative_augmentations = self._get_augmentations('negative_augmentations')

    def _get_augmentations(self, key: str) -> A.Compose:
        """설정 파일로부터 Albumentations 증강 파이프라인을 생성합니다."""
        aug_list = []
        params = self.config['augmentation_params'].get(key, {})
        for aug_name, aug_params in params.items():
            if hasattr(A, aug_name):
                aug_list.append(getattr(A, aug_name)(**aug_params))
        
        bbox_params = A.BboxParams(format='yolo', label_fields=['class_labels'], min_visibility=0.2) if key == 'object_augmentations' else None
        return A.Compose(aug_list, bbox_params=bbox_params)

    def generate(self):
        """메인 데이터 생성 함수"""
        print("🚀 Starting dataset generation...")
        
        # 기존 데이터셋 폴더가 있다면 삭제
        if os.path.exists(self.dataset_dir):
            shutil.rmtree(self.dataset_dir)
            print(f"🧹 Removed existing dataset directory: {self.dataset_dir}")

        # 임시 폴더 생성
        temp_dir = os.path.join(self.dataset_dir, "temp")
        os.makedirs(temp_dir)

        # 1. Positive 샘플 생성 (객체 + 배경)
        self._generate_positive_samples(temp_dir)

        # 2. Negative 샘플 생성
        self._generate_negative_samples(temp_dir)

        # 3. Train/Val 분할
        self._split_dataset(temp_dir)
        
        # 임시 폴더 삭제
        shutil.rmtree(temp_dir)
        print("\n🎉 Dataset generation complete!")

    def _generate_positive_samples(self, output_dir: str):
        """객체와 배경을 합성하여 Positive 샘플을 생성합니다."""
        print("\n[Step 1/3] Generating positive samples...")
        bg_image_paths = get_image_paths(self.config['background_images_dir'])
        if not bg_image_paths:
            raise ValueError("No background images found!")

        file_idx = 0
        for class_info in tqdm(self.config['classes'], desc="Processing classes"):
            class_id = class_info['class_id']
            object_image_paths = get_image_paths(class_info['object_images_dir'])
            num_augs = class_info['num_augmentations_per_image']

            for obj_path in tqdm(object_image_paths, desc=f"  - Class '{class_info['class_name']}'", leave=False):
                obj_img, alpha = read_image(obj_path)
                if obj_img is None or alpha is None:
                    continue

                h_orig, w_orig = obj_img.shape[:2]

                for _ in range(num_augs):
                    # 랜덤 배경 선택 및 리사이즈
                    bg_path = random.choice(bg_image_paths)
                    bg_img, _ = read_image(bg_path)
                    if bg_img is None:
                        continue
                    
                    canvas = cv2.resize(bg_img, (self.canvas_size, self.canvas_size))

                    # 객체 크기 및 위치 랜덤 조정
                    scale = random.uniform(0.2, 0.8)
                    w_new, h_new = int(w_orig * scale), int(h_orig * scale)
                    
                    if w_new == 0 or h_new == 0: continue

                    obj_resized = cv2.resize(obj_img, (w_new, h_new))
                    alpha_resized = cv2.resize(alpha, (w_new, h_new))
                    
                    x_offset = random.randint(0, self.canvas_size - w_new)
                    y_offset = random.randint(0, self.canvas_size - h_new)

                    # 알파 블렌딩으로 객체 합성
                    alpha_3d = np.stack([alpha_resized]*3, axis=-1) / 255.0
                    canvas[y_offset:y_offset+h_new, x_offset:x_offset+w_new] = \
                        canvas[y_offset:y_offset+h_new, x_offset:x_offset+w_new] * (1 - alpha_3d) + obj_resized * alpha_3d

                    # BBox 계산 (YOLO 형식)
                    x_center = (x_offset + w_new / 2) / self.canvas_size
                    y_center = (y_offset + h_new / 2) / self.canvas_size
                    width_norm = w_new / self.canvas_size
                    height_norm = h_new / self.canvas_size

                    # 증강 적용
                    augmented = self.object_augmentations(
                        image=canvas.astype(np.uint8), 
                        bboxes=[[x_center, y_center, width_norm, height_norm]], 
                        class_labels=[class_id]
                    )
                    
                    final_img = augmented['image']
                    if len(augmented['bboxes']) > 0:
                        final_bbox = augmented['bboxes'][0]
                        
                        # 파일 저장
                        img_name = f"img_{file_idx}.jpg"
                        label_name = f"img_{file_idx}.txt"
                        cv2.imwrite(os.path.join(output_dir, img_name), final_img)
                        with open(os.path.join(output_dir, label_name), 'w') as f:
                            f.write(f"{class_id} {final_bbox[0]:.6f} {final_bbox[1]:.6f} {final_bbox[2]:.6f} {final_bbox[3]:.6f}\n")
                        
                        file_idx += 1

    def _generate_negative_samples(self, output_dir: str):
        """네거티브 이미지를 증강합니다."""
        print("\n[Step 2/3] Generating negative samples...")
        neg_dir = self.config.get('negative_images_dir')
        if not neg_dir or not os.path.exists(neg_dir):
            print("Negative images directory not found or specified. Skipping.")
            return

        neg_image_paths = get_image_paths(neg_dir)
        num_augs = self.config.get('num_negative_augmentations', 1)
        
        file_idx = 0
        for img_path in tqdm(neg_image_paths, desc="Processing negative images"):
            img, _ = read_image(img_path)
            if img is None:
                continue
            
            img = cv2.resize(img, (self.canvas_size, self.canvas_size))

            for _ in range(num_augs):
                augmented = self.negative_augmentations(image=img)
                final_img = augmented['image']
                
                # 네거티브 샘플은 빈 라벨 파일을 가짐
                img_name = f"neg_{file_idx}.jpg"
                label_name = f"neg_{file_idx}.txt"
                cv2.imwrite(os.path.join(output_dir, img_name), final_img)
                with open(os.path.join(output_dir, label_name), 'w') as f:
                    f.write("") # 빈 파일 생성
                
                file_idx += 1

    def _split_dataset(self, temp_dir: str):
        """생성된 데이터를 train/val로 분할하여 최종 폴더 구조로 복사합니다."""
        print("\n[Step 3/3] Splitting dataset into train/validation sets...")
        
        image_files = [f for f in os.listdir(temp_dir) if f.endswith('.jpg')]
        random.shuffle(image_files)
        
        split_idx = int(len(image_files) * self.config['train_ratio'])
        train_files = image_files[:split_idx]
        val_files = image_files[split_idx:]

        # YOLO 폴더 구조 생성
        for sub in ['images/train', 'images/val', 'labels/train', 'labels/val']:
            os.makedirs(os.path.join(self.dataset_dir, sub), exist_ok=True)

        # 파일 복사
        for files, split_type in zip([train_files, val_files], ['train', 'val']):
            for img_name in tqdm(files, desc=f"Copying {split_type} files"):
                base_name = os.path.splitext(img_name)[0]
                label_name = f"{base_name}.txt"
                
                # 이미지 복사
                shutil.copy(
                    os.path.join(temp_dir, img_name),
                    os.path.join(self.dataset_dir, 'images', split_type, img_name)
                )
                # 라벨 복사
                shutil.copy(
                    os.path.join(temp_dir, label_name),
                    os.path.join(self.dataset_dir, 'labels', split_type, label_name)
                )
        
        print(f"\n📊 Dataset split summary:")
        print(f"  - Train images: {len(train_files)}")
        print(f"  - Validation images: {len(val_files)}")
        print(f"  - Total images: {len(image_files)}")
