from src.utils.dataset_audio_utils import resample_all_in_dir

def main(input_dir, output_dir, target_sr=16000):
    resample_all_in_dir(input_dir,output_dir,target_sr=target_sr)
    


if __name__ == "__main__":
    main()