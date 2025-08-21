import mlflow



def setup_mlflow(args):
    mlflow.set_tracking_uri(args.mlflow_log_path)
    mlflow.set_experiment("yamnet")



    