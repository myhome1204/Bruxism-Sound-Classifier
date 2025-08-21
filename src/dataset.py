import os
from dotenv import load_dotenv
load_dotenv()
import pickle
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
import logging
ENV_MAP = {
        'train': 'TRAIN_DATASET_PATHS',
        'test': 'TEST_DATASET_PATHS',
        'non_bruxism': 'NON_BRUXISM_DATASET_PATHS',
    }
logger = logging.getLogger(__name__)

# class LogMelDataset(tf.data.Dataset):
#     # https://www.tensorflow.org/guide/data_performance?hl=ko
#     def __new__(cls, pkl_paths, batch_size=32, shuffle=True):
#         logmel_list = []
#         for pkl_path in pkl_paths:
#             with open(pkl_path, 'rb') as f:
#                 data = pickle.load(f)
#                 for key, feature_dict in data.items():
#                     if 'log_mel' in feature_dict:
#                         logmel_list.append(feature_dict['log_mel'])
#                     else:
#                         print(f"[WARNING] '{key}' 에 'log_mel' 없음")
#         if not logmel_list:
#             raise ValueError(" logmel_list가 비어 있습니다.")
#         logmel_array = np.array(logmel_list)

#         dataset = tf.data.Dataset.from_tensor_slices(logmel_array)
#         dataset = dataset.map(lambda x: tf.expand_dims(x, -1))  # (H, W) → (H, W, 1)
#         if shuffle:
#             dataset = dataset.shuffle(buffer_size=len(logmel_array))
#         dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
#         return dataset



# class EmbedingDataset(tf.data.Dataset):
#     # https://www.tensorflow.org/guide/data_performance?hl=ko
#     def __new__(cls, pkl_path , batch_size= 32, shuffle = True):
#         embedding_list = []
#         for pkl_path in pkl_path:
#             with open(pkl_path,'rb') as f:
#                 embed_data = pickle.load(f)
#                 for key, feature_dict in embed_data.items():
#                     if 'embedding' in feature_dict:
#                         embedding_list.append(feature_dict['embedding'])
#                     else:
#                         print(f"[WARNING] '{key}' 에 'embedding' 없음")

#         embed_array = np.array(embedding_list)
#         if not embedding_list:
#             raise ValueError(" logmel_list가 비어 있습니다.")
#         dataset = tf.data.Dataset.from_tensor_slices(embed_array)
#         dataset = dataset.map(lambda x: tf.expand_dims(x, -1))
#         if shuffle:
#             dataset = dataset.shuffle(buffer_size=len(embed_array))
#         dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
#         return dataset 

def load_embedding_array(pkl_paths):
    embedding_list = []
    for pkl_path in pkl_paths:
        with open(pkl_path,'rb') as f:
            embed_data = pickle.load(f)
            for key, feature_dict in embed_data.items():
                if 'embedding' in feature_dict:
                    embedding_list.append(feature_dict['embedding'])
    return np.array(embedding_list)

def load_logmel_array(pkl_paths):
    logmel_list = []
    for pkl_path in pkl_paths:
        with open(pkl_path,'rb') as f:
            data = pickle.load(f)
            for key, feature_dict in data.items():
                if 'log_mel' in feature_dict:
                    logmel_list.append(feature_dict['log_mel'])
    return np.array(logmel_list)

def make_tf_dataset(np_array, batch_size=32, shuffle=True):
    # (x, x) 
    ds = tf.data.Dataset.from_tensor_slices((np_array, np_array))
    ds = ds.map(lambda x, y: (tf.expand_dims(x, -1), tf.expand_dims(y, -1)))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(np_array))
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

def get_dataset(model_name,mode = 'train'):
    '''
    model_name : str , - (conv1d_embed,conv2d_logmel,mlp_embed,mlp_logmel)
    mode : str , - 데이터셋 종류 (예 : train ,test , non_bruxsim)
    '''
    if mode not in ENV_MAP:
        logger.error(f"지원하지 않는 mode: {mode}")
        raise ValueError(f"지원하지 않는 mode: {mode}")

    data_type = model_name.split('_')[1] # (embed, logmle 중 1)
    data_paths_str = os.getenv(ENV_MAP[mode])
    data_paths = data_paths_str.split(",") if data_paths_str else []
    data = load_logmel_array(data_paths) if data_type == 'logmel' else load_embedding_array(data_paths)

    if mode == 'train':
        X_train, X_val = train_test_split(data, test_size=0.2)
        train_data,val_data = make_tf_dataset(X_train),make_tf_dataset(X_val)
        return train_data,val_data
    
    return make_tf_dataset(data)


def get_train_dataset(model_name):
    data_paths_str = os.getenv("TRAIN_DATASET_PATHS")
    data_paths = data_paths_str.split(",") if data_paths_str else []
    data_type = model_name.split('_')[1]
    data = None
    if data_type == 'logmel':
        data  = load_logmel_array(data_paths)
        
    elif data_type == 'embed':
        data  = load_embedding_array(data_paths)
    X_train, X_val = train_test_split(data, test_size=0.2)
    train_data,val_data = make_tf_dataset(X_train),make_tf_dataset(X_val)
    return train_data,val_data

def get_test_dataset(model_name):
    data_paths_str = os.getenv("TEST_DATASET_PATHS")
    data_paths = data_paths_str.split(",") if data_paths_str else []
    data_type = model_name.split('_')[1]
    data = None
    if data_type == 'logmel':
        data  = load_logmel_array(data_paths)
        
    elif data_type == 'embed':
        data  = load_embedding_array(data_paths)
    test_data  = make_tf_dataset(data)
    return test_data

def get_non_bruxism_dataset(model_name):
    data_paths_str = os.getenv("NON_BRUXISM_DATASET_PATHS")
    data_paths = data_paths_str.split(",") if data_paths_str else []
    data_type = model_name.split('_')[1]
    data = None
    if data_type == 'logmel':
        data  = load_logmel_array(data_paths)
        
    elif data_type == 'embed':
        data  = load_embedding_array(data_paths)
    test_data  = make_tf_dataset(data)
    return test_data