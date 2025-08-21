import argparse
import json

def parse_args():
    parser = argparse.ArgumentParser(description="AutoEncoder 기반 학습 스크립트")

    # Config JSON
    parser.add_argument("--config", type=str, help="JSON config 파일 경로")

    # 기본 학습 설정
    parser.add_argument("--model_name", type=str, help="모델 이름 (conv1d_embed, conv2d_logmel, mlp_logmel, mlp_embed 중 택1)")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning Rate")
    parser.add_argument("--epochs", type=int, default=50, help="학습 epoch 수")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--loss_fn", type=str, default="mse", help="손실 함수 이름 (mse, mae, huber)")
    parser.add_argument("--optimizer", type=str, default="adam", help="Optimizer 이름 (adam, sgd, rmsprop) ")
    parser.add_argument("--metrics", nargs='+', default=["mae"], help="모델 평가 metric 리스트")

    # Callback 관련 설정
    parser.add_argument("--monitor", type=str, default="val_loss", help="모델 성능 모니터링 지표")
    parser.add_argument("--mode", type=str, default="auto", choices=["auto", "min", "max"], help="모니터링 기준")
    parser.add_argument("--verbose", type=int, default=1, help="verbose 레벨")

    # EarlyStopping 설정
    parser.add_argument("--early_stop_min_delta", type=float, default=0.0, help="EarlyStopping 개선 최소 변화량")
    parser.add_argument("--early_stop_patience", type=int, default=5, help="EarlyStopping patience")

    # ReduceLROnPlateau 설정
    parser.add_argument("--learning_rate_min_delta", type=float, default=0.0001, help="ReduceLROnPlateau 개선 최소 변화량")
    parser.add_argument("--learning_rate_patience", type=int, default=4, help="ReduceLROnPlateau patience")

    # Checkpoint / CSV Logger
    parser.add_argument("--check_file_path", type=str, help="ModelCheckpoint 저장 경로")
    parser.add_argument("--csv_file_path", type=str, help="CSVLogger 저장 경로")

    # MLflow 설정
    parser.add_argument("--mlflow_log_path", type=str, help="MLflow 로그 저장 경로")

    # Logging 설정
    parser.add_argument("--logging_path", type=str, help="로그 저장 파일 경로")
    parser.add_argument("--logging_basic_level", type=str, default='DEBUG', help="logging.basicConfig 레벨")
    parser.add_argument("--logging_console_level", type=str, default='INFO', help="콘솔 로그 레벨")
    parser.add_argument("--logging_file_level", type=str, default='INFO', help="파일 로그 레벨")

    # 모델 저장 경로
    parser.add_argument("--model_save_path", type=str, help="모델 저장 경로")
    
    # 시각화 자료 저장 경로
    parser.add_argument("--plot_save_path", type=str, help="모델 저장 경로")


    args = parser.parse_args()

    # config 파일 적용
    if args.config:
        with open(args.config, 'r') as f:
            config_args = json.load(f)
        for key, value in config_args.items():
            if hasattr(args, key):
                setattr(args, key, value)

    return args
