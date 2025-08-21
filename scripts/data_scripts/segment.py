from src.utils.dataset_audio_utils import segment_wav_dir


def main(input_dir, output_dir, segment_duration=0.96, sample_rate=16000):
    segment_wav_dir(input_dir, output_dir, segment_duration=segment_duration, sample_rate=sample_rate)
    

if __name__ == "__main__":
    main()