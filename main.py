import os
import questionary
from src.utils import load_config
from src.data_generator import DataGenerator
from src.trainer import Trainer

def main():
    """
    YOLO 학습 파이프라인을 위한 대화형 인터페이스
    """
    # 비대화형 셸에서는 실행되지 않도록 처리
    if not os.isatty(0):
        print("❌ 이 대화형 인터페이스는 비대화형 셸에서 지원되지 않습니다.")
        return

    try:
        while True:
            print("\n" + "="*50)
            print(" YOLO 학습 파이프라인")
            print("="*50)
            
            task = questionary.select(
                "어떤 작업을 실행하시겠습니까? (엔터로 선택)",
                choices=[
                    "1. 데이터셋 생성 (Generate dataset)",
                    "2. YOLO 모델 학습 (Train YOLO model)",
                    "3. 데이터셋 생성 및 YOLO 모델 학습 (Generate & Train All)",
                    questionary.Separator(),
                    "4. 종료 (Exit)"
                ],
                use_indicator=True
            ).ask()

            if not task or task == "4. 종료 (Exit)":
                print("\n👋 프로그램을 종료합니다.")
                break

            # --- 설정 파일 경로 입력 ---
            config_path = questionary.text(
                "설정 파일(config.yaml)의 경로를 입력하세요:",
                default="config.yaml",
                validate=lambda p: True if os.path.exists(p) else f"경로에 파일이 없습니다: '{p}'"
            ).ask()

            if not config_path:  # 사용자가 Ctrl+C로 종료
                print("\n👋 작업을 취소했습니다. 메인 메뉴로 돌아갑니다.")
                continue

            # --- 선택된 작업 실행 ---
            print("-" * 50)

            # 설정 파일 로드
            try:
                config = load_config(config_path)
                print(f"✅ 설정 파일을 불러왔습니다: {config_path}")
            except Exception as e:
                print(f"❌ 설정 파일 로드 중 오류가 발생했습니다: {e}")
                continue

            # 작업 실행
            if task == "1. 데이터셋 생성 (Generate dataset)":
                data_generator = DataGenerator(config)
                data_generator.generate()
            elif task == "2. YOLO 모델 학습 (Train YOLO model)":
                trainer = Trainer(config)
                trainer.train()
            elif task == "3. 데이터셋 생성 및 YOLO 모델 학습 (Generate & Train All)":
                data_generator = DataGenerator(config)
                data_generator.generate()
                print("\n" + "="*20 + " 학습 단계로 진행 " + "="*20 + "\n")
                trainer = Trainer(config)
                trainer.train()

            print("\n🎉 작업이 완료되었습니다!")
            questionary.press_any_key_to_continue("계속하려면 아무 키나 누르세요...").ask()

    except KeyboardInterrupt:
        print("\n👋 사용자에 의해 작업이 중단되었습니다.")
        return

if __name__ == '__main__':
    main()
