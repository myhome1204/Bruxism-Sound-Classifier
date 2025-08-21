from src.dataset import get_dataset
from src.utils.mlflow_utils import setup_mlflow
import mlflow
from src.utils.logger_utils import setup_logging
from src.utils.parse_utils import parse_args
from src.train import train
from src.utils.callback_utils import get_callbacks
from src.predict import evaluate_reconstruction_error
from src.utils.callback_utils import get_callbacks
from src.utils.seed_utils import set_seed
from src.utils.visual_utils import plot_recon_error_summary
import logging
#  wget https://storage.googleapis.com/audioset/yamnet.h5




def main():
    set_seed(42)
    args = parse_args()
    setup_logging(args)
    setup_mlflow(args)
    logger = logging.getLogger(__name__)
    train_data,val_data = get_dataset(
        model_name = args.model_name,
        mode = 'train'
    )

    test_data = get_dataset(
        model_name = args.model_name,
        mode = 'test'
    )

    non_bruxism_data = get_dataset(
        model_name = args.model_name,
        mode = 'non_bruxism'
    )

    callbacks = get_callbacks(
        monitor = args.monitor,
        mode =args.mode ,verbose = args.verbose,
        early_stop_min_delta = args.early_stop_min_delta,learning_rate_min_delta=args.learning_rate_min_delta,
        early_stop_patience =args.early_stop_patience,learning_rate_patience = args.learning_rate_patience,
        check_file_path  = args.check_file_path ,csv_file_path = args.csv_file_path
    )
    # for x, y in train_data.take(1):
    #     print(f"x shape: {x.shape}, dtype: {x.dtype}")
    #     print(f"y shape: {y.shape}, dtype: {y.dtype}")
    #     print("x sample:\n", x.numpy())
    #     print("y sample:\n", y.numpy())

    with mlflow.start_run(run_name=f"{args.model_name}_run"):
        mlflow.set_tags({
                "model": args.model_name,
                "dataset": args.model_name.split('_')[1],
                "experimenter": "yamnet",
            })
        
        model ,history = train(
            model_name = args.model_name,
            train_data = train_data,
            val_data = val_data,
            callbacks = callbacks,
            loss_fn = args.loss_fn,
            optimizer = args.optimizer,
            metrics = [args.metrics] if isinstance(args.metrics, str) else args.metrics,
            epochs= args.epochs,
            batch_size = args.batch_size,
            verbose=args.verbose
        )
        model.save(f"{args.model_save_path}/{args.model_name}.keras", save_format="keras")
        mlflow.log_artifact(f"{args.model_save_path}/{args.model_name}.keras")

        pred_mean_error, pred_std_error, pred_errors = evaluate_reconstruction_error(model, test_data, model_name=args.model_name)

        non_bruxism_mean_error,non_bruxism_std_error,non_bruxism_errors = evaluate_reconstruction_error(model,non_bruxism_data,model_name=args.model_name)

        plot_recon_error_summary(pred_errors,non_bruxism_errors,save_path=args.plot_save_path,model_name=args.model_name)
        logger.info(f"pred_mean_error : {pred_mean_error} pred_std_error : {pred_std_error}")
        logger.info(f"non_bruxism_mean_error : {non_bruxism_mean_error} non_bruxism_std_error: {non_bruxism_std_error}")
        
        mlflow.log_param("recon_error_mean", pred_mean_error)

        mlflow.log_param("recon_error_std", pred_std_error)
        


        # 여기서 이제 embed, spect에 대한 재구성 분포 그래프 를 그리는함수를 만들어서 그린뒤에 mlflow 에 plt.savefig("outputs/recon_error_dist.png"),mlflow.log_artifact("outputs/recon_error_dist.png") 로 저장

        # mlflow.log_metric("f1_score", final_f1_score) threshold 가 정해지고 그다음에 f1_score 생성. 

    
if __name__ == "__main__":
    # trian시 argparse사용법
    # git bash에서 
    # python main.py --config configs/train/exp1_best.json 실행.
    main()

