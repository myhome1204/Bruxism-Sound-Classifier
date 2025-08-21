from src.utils.dataset_audio_utils import extract_all_features


def main(segment_root_dir, output_pkl_path, yamnet_model):
    extract_all_features(segment_root_dir=segment_root_dir, output_pkl_path=output_pkl_path, yamnet_model=yamnet_model)

if __name__ == "__main__":
    main()