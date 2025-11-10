import os
import yaml
from ultralytics import YOLO
from typing import Dict, Any

class Trainer:
    """YOLO 모델을 학습하고 평가하는 클래스."""
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.dataset_dir = config['dataset_name']
        self.training_params = config['training_params']

    def train(self):
        """YOLO 모델 학습을 시작합니다."""
        print("\n🚀 Starting YOLO model training...")

        # 1. dataset.yaml 파일 생성
        yaml_path = self._create_dataset_yaml()
        print(f"✅ Created dataset YAML file: {yaml_path}")

        # 2. YOLO 모델 학습
        model = YOLO(self.training_params['model'])
        
        print("\n" + "="*50)
        print("YOLO Training Parameters:")
        for key, value in self.training_params.items():
            print(f"  - {key}: {value}")
        print("="*50 + "\n")

        results = model.train(
            data=yaml_path,
            epochs=self.training_params['epochs'],
            imgsz=self.config['canvas_size'],
            batch=self.training_params['batch'],
            device=self.training_params['device'],
            workers=self.training_params['workers'],
            amp=self.training_params['amp'],
            cache=self.training_params['cache'],
            close_mosaic=self.training_params['close_mosaic'],
            project=self.training_params['project'],
            name=self.training_params['name']
        )
        
        print("\n🎉 Training complete!")
        
        # 3. 모델 변환 (선택 사항)
        export_format = self.training_params.get('export_format')
        if export_format:
            self._export_model(results.save_dir, export_format)

    def _create_dataset_yaml(self) -> str:
        """학습에 필요한 dataset.yaml 파일을 생성합니다."""
        dataset_path = os.path.abspath(self.dataset_dir)
        yaml_path = os.path.join(self.dataset_dir, "dataset.yaml")

        class_names = [c['class_name'] for c in sorted(self.config['classes'], key=lambda x: x['class_id'])]

        yaml_content = {
            'train': os.path.join(dataset_path, 'images/train'),
            'val': os.path.join(dataset_path, 'images/val'),
            'nc': len(class_names),
            'names': class_names
        }

        with open(yaml_path, 'w') as f:
            yaml.dump(yaml_content, f, default_flow_style=False, sort_keys=False)
        
        return yaml_path

    def _export_model(self, save_dir: str, format: str):
        """학습된 최상의 모델을 지정된 형식으로 변환합니다."""
        print(f"\n🚀 Exporting model to {format} format...")
        
        best_model_path = os.path.join(save_dir, 'weights', 'best.pt')
        if not os.path.exists(best_model_path):
            print(f"⚠️ Could not find best model at {best_model_path}. Skipping export.")
            return

        model = YOLO(best_model_path)
        try:
            model.export(format=format, imgsz=self.config['canvas_size'])
            print(f"✅ Model successfully exported to {format} format.")
        except Exception as e:
            print(f"❌ Failed to export model: {e}")

