import librosa
import soundfile as sf
import os
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import scipy.io.wavfile as wavfile
from sklearn.cluster import KMeans
import pickle
from tqdm import tqdm
from sklearn.decomposition import PCA
import shutil
from audiomentations import Compose, AddGaussianNoise, Shift,TimeStretch,PitchShift


def preprocess_wav_for_yamnet(wav_data):
    if len(wav_data.shape) == 2:  # 스테레오 파일일 경우
            wav_data = np.mean(wav_data, axis=1)  # 두 채널을 평균 내어 모노로 변환
        # duration = len(wav_data) / sample_rate
    waveform = wav_data / tf.int16.max
    return waveform

def resample_all_in_dir(input_dir, output_dir, target_sr=16000):
    os.makedirs(output_dir, exist_ok=True)
    for filename in os.listdir(input_dir):
        if filename.endswith(".wav"):
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename)

            y, sr = librosa.load(input_path, sr=None)
            if sr != target_sr:
                y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)

            sf.write(output_path, y, target_sr)
            print(f"{filename} resampled to {target_sr} Hz")


def segment_wav_dir(input_dir, output_dir, segment_duration=0.96, sample_rate=16000):
    os.makedirs(output_dir, exist_ok=True)
    segment_length = int(segment_duration * sample_rate)  
    for filename in os.listdir(input_dir):
        if filename.endswith(".wav"):
            input_path = os.path.join(input_dir, filename)
            basename = os.path.splitext(filename)[0]
            segment_dir = os.path.join(output_dir, basename)
            os.makedirs(segment_dir, exist_ok=True)

            y, sr = librosa.load(input_path, sr=sample_rate)  

            num_segments = len(y) // segment_length
            for i in range(num_segments):
                start = i * segment_length
                end = start + segment_length
                segment = y[start:end]

                segment_filename = f"segment_{i:03d}.wav"
                segment_path = os.path.join(segment_dir, segment_filename)
                sf.write(segment_path, segment, sample_rate)

            print(f"{filename}: {num_segments} segments saved to {segment_dir}")


def compare_yamnet_visuals(model, wav_paths, class_names, top_n=10, ncols=2, figsize=(12, 5)):
    n_files = len(wav_paths)
    nrows = (n_files + ncols - 1) // ncols  
    fig, axes = plt.subplots(nrows=nrows*3, ncols=ncols, figsize=(figsize[0]*ncols, figsize[1]*nrows))

    if n_files == 1:
        axes = np.expand_dims(axes, axis=0)  

    for idx, wav_path in enumerate(wav_paths):
        row_offset = (idx // ncols) * 3
        col = idx % ncols
        sr, wav_data = wavfile.read(wav_path)
        waveform = wav_data.astype(np.float32) / np.iinfo(np.int16).max
        waveform = tf.convert_to_tensor(waveform, dtype=tf.float32)
        scores, embeddings, spectrogram = model(waveform)
        scores_np = scores.numpy()
        spectrogram_np = spectrogram.numpy()
        mean_scores = np.mean(scores_np, axis=0)
        top_class_indices = np.argsort(mean_scores)[::-1][:top_n]
        axes[row_offset][col].plot(waveform)
        axes[row_offset][col].set_xlim([0, len(waveform)])
        axes[row_offset][col].set_title(f"Waveform: {wav_path.split('/')[-1]}", fontsize=10)
        axes[row_offset+1][col].imshow(spectrogram_np.T, aspect='auto', interpolation='nearest', origin='lower')
        axes[row_offset+1][col].set_title("Log-Mel Spectrogram", fontsize=10)

        axes[row_offset+2][col].imshow(scores_np[:, top_class_indices].T, aspect='auto', interpolation='nearest', cmap='gray_r')
        patch_padding = (0.025 / 2) / 0.01
        axes[row_offset+2][col].set_xlim([-patch_padding-0.5, scores.shape[0] + patch_padding-0.5])
        axes[row_offset+2][col].set_yticks(range(top_n))
        axes[row_offset+2][col].set_yticklabels([class_names[i] for i in top_class_indices])
        axes[row_offset+2][col].set_title("Top-N Class Scores", fontsize=10)
    plt.tight_layout()
    plt.show()

def extract_features(wav_path, model):
    sample_rate, wav_data = wavfile.read(wav_path)
    waveform = preprocess_wav_for_yamnet(wav_data)
    # waveform = wav_data / tf.int16.max
    waveform = tf.convert_to_tensor(waveform, dtype=tf.float32)

    scores, embeddings, spectrogram = model(waveform)

    embedding_mean = tf.reduce_mean(embeddings, axis=0).numpy()
    log_mel_spectrogram = spectrogram.numpy()

    return {
        'embedding': embedding_mean,              
        'log_mel': log_mel_spectrogram             
    }

# def extract_all_features(segment_root_dir, output_pkl_path, yamnet_model):
    
#     features_dict = {}

#     for subdir in os.listdir(segment_root_dir):
#         subdir_path = os.path.join(segment_root_dir, subdir)
#         if not os.path.isdir(subdir_path):
#             continue

#         for fname in tqdm(os.listdir(subdir_path), desc=f"Processing {subdir}"):
#             if not fname.endswith(".wav"):
#                 continue

#             wav_path = os.path.join(subdir_path, fname)
#             try:
#                 features = extract_features(wav_path, yamnet_model)
#                 features_dict[f"{subdir}/{fname}"] = features
#             except Exception as e:
#                 print(f" 실패 :  {wav_path}: {e}")

#     with open(output_pkl_path, 'wb') as f:
#         pickle.dump(features_dict, f)
#     print(f"저장 성공 :  {output_pkl_path}")

def extract_all_features(segment_root_dir, output_pkl_path, yamnet_model):
    features_dict = {}

    for root, dirs, files in os.walk(segment_root_dir):
        for fname in tqdm(files, desc=f"Processing {os.path.basename(root)}"):
            if not fname.endswith(".wav"):
                continue

            wav_path = os.path.join(root, fname)
            try:
                features = extract_features(wav_path, yamnet_model)
                # 저장 키는 segment_root_dir 기준 상대경로로 생성
                rel_path = os.path.relpath(wav_path, segment_root_dir)
                features_dict[rel_path] = features
            except Exception as e:
                print(f" 실패 : {wav_path}: {e}")

    with open(output_pkl_path, 'wb') as f:
        pickle.dump(features_dict, f)
    print(f" 저장 성공 : {output_pkl_path}")



def save_clustered_segments(filenames, labels, segment_root_dir, output_dir):
    for fname, label in zip(filenames, labels):
        src_path = os.path.join(segment_root_dir, fname)
        subdir = os.path.dirname(fname)
        filename = os.path.basename(fname)
        dst_dir = os.path.join(output_dir, subdir, f"cluster_{label}")
        os.makedirs(dst_dir, exist_ok=True)
        dst_path = os.path.join(dst_dir, filename)
        shutil.copy2(src_path, dst_path)

def count_wav_files_in_filtered_dir(filtered_root):
    result = {}
    for dir_name in os.listdir(filtered_root):
        sub_dir = os.path.join(filtered_root, dir_name, "cluster_0")
        if not os.path.isdir(sub_dir):
            continue
        wav_files = [f for f in os.listdir(sub_dir) if f.endswith(".wav")]
        result[dir_name] = len(wav_files)

    for k, v in result.items():
        print(f"{k}/cluster_0: {v}개")
    
def split_filtered_dataset_with_features(
    filtered_root_dir,
    output_base_dir,
    features_pkl_path,
    train_dirs=['teeth_grinding5', 'teeth_grinding6', 'teeth_grinding8'],
    test_dirs=['teeth_grinding1', 'teeth_grinding2', 'teeth_grinding3', 'teeth_grinding4', 'teeth_grinding7'],
    mode=""
):
    suffix = f"_{mode}" if mode else ""
    train_subdir = f"train{suffix}"
    test_subdir = f"test{suffix}"
    os.makedirs(os.path.join(output_base_dir, train_subdir), exist_ok=True)
    os.makedirs(os.path.join(output_base_dir, test_subdir), exist_ok=True)
    os.makedirs(os.path.join(output_base_dir,'pkl') ,exist_ok = True)

    with open(features_pkl_path, 'rb') as f:
        all_features = pickle.load(f)

    train_features = {}
    test_features = {}

    for dir_name in train_dirs:
        cluster_path = os.path.join(filtered_root_dir, dir_name, 'cluster_0')
        for fname in os.listdir(cluster_path):
            if fname.endswith('.wav'):
                src_path = os.path.join(cluster_path, fname)
                new_fname = f"{dir_name}_{fname}"
                dst_path = os.path.join(output_base_dir, 'train', new_fname)
                shutil.copy(src_path, dst_path)

                key = f"{dir_name}/{fname}"
                if key in all_features:
                    train_features[new_fname] = all_features[key]


    for dir_name in test_dirs:
        cluster_path = os.path.join(filtered_root_dir, dir_name, 'cluster_0')
        for fname in os.listdir(cluster_path):
            if fname.endswith('.wav'):
                src_path = os.path.join(cluster_path, fname)
                new_fname = f"{dir_name}_{fname}"
                dst_path = os.path.join(output_base_dir, 'test', new_fname)
                shutil.copy(src_path, dst_path)

                key = f"{dir_name}/{fname}"
                if key in all_features:
                    test_features[new_fname] = all_features[key]


    with open(os.path.join(output_base_dir,'pkl', f'train_features{suffix}.pkl'), 'wb') as f:
        pickle.dump(train_features, f)

    with open(os.path.join(output_base_dir,'pkl' ,f'test_features{suffix}.pkl'), 'wb') as f:
        pickle.dump(test_features, f)

    print(f"저장 완료\n- WAV: {output_base_dir}/train, {output_base_dir}/test\n- Features: train_features.pkl, test_features.pkl")


def augment_noise_shift(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    augment = Compose([
        AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.01, p=1.0),
        Shift(min_fraction=-0.2, max_fraction=0.2, p=1.0)
    ])

    for fname in os.listdir(input_dir):
        if fname.endswith(".wav"):
            path = os.path.join(input_dir, fname)
            samples, sr = librosa.load(path, sr=None)
            augmented_samples = augment(samples=samples, sample_rate=sr)
            sf.write(os.path.join(output_dir, fname), augmented_samples, sr)
    print(f"Noise + Shift 증강 완료: {output_dir}")

def augment_noise_stretch(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    augment = Compose([
        AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.01, p=1.0),
        TimeStretch(min_rate=0.9, max_rate=1.1, p=1.0)
    ])

    for fname in os.listdir(input_dir):
        if fname.endswith(".wav"):
            path = os.path.join(input_dir, fname)
            samples, sr = librosa.load(path, sr=None)
            augmented_samples = augment(samples=samples, sample_rate=sr)
            sf.write(os.path.join(output_dir, fname), augmented_samples, sr)
    print(f"Noise + Stretch 증강 완료: {output_dir}")

def augment_shift_pitch(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    augment = Compose([
        Shift(min_fraction=-0.2, max_fraction=0.2, p=1.0),
        PitchShift(min_semitones=-2, max_semitones=2, p=1.0)
    ])

    for fname in os.listdir(input_dir):
        if fname.endswith(".wav"):
            path = os.path.join(input_dir, fname)
            samples, sr = librosa.load(path, sr=None)
            augmented_samples = augment(samples=samples, sample_rate=sr)
            sf.write(os.path.join(output_dir, fname), augmented_samples, sr)
    print(f"Shift + PitchShift 증강 완료: {output_dir}")