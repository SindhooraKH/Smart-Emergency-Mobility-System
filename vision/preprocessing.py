import os
import librosa
import librosa.display
import numpy as np
import cv2
import random
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical

def augment_audio(audio, sr):
    """Applies random augmentation to audio."""
    choice = random.choice(['noise', 'pitch', 'none'])
    if choice == 'noise':
        noise = np.random.randn(len(audio))
        return audio + 0.005 * noise
    elif choice == 'pitch':
        n_steps = random.uniform(-2, 2)
        return librosa.effects.pitch_shift(y=audio, sr=sr, n_steps=n_steps)
    return audio

def create_spectrogram(file_path, target_shape=(128, 128), augment=False):
    try:
        # Load audio file (3-5 seconds recommended)
        audio, sr = librosa.load(file_path, duration=5.0)
        
        if augment:
            audio = augment_audio(audio, sr)
        
        # Create Mel Spectrogram
        spectrogram = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
        
        # Convert to Decibels (log scale)
        s_db = librosa.power_to_db(spectrogram, ref=np.max)
        
        # Normalize to 0-1 range
        s_db_norm = (s_db - s_db.min()) / (s_db.max() - s_db.min())
        
        # Resize to fixed dimensions
        resized_spectrogram = cv2.resize(s_db_norm, target_shape)
        
        # Add channel dimension (for CNN)
        return resized_spectrogram.reshape(target_shape[0], target_shape[1], 1)
        
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

def load_dataset(data_dir, target_shape=(128, 128)):
    X = []
    y = []
    classes = ['ambulance', 'normal']
    
    for label in classes:
        folder_path = os.path.join(data_dir, label)
        if not os.path.exists(folder_path):
            print(f"Warning: Folder {folder_path} does not exist.")
            continue
            
        for file in os.listdir(folder_path):
            if file.endswith('.wav'):
                file_path = os.path.join(folder_path, file)
                # Original Sample
                spec = create_spectrogram(file_path, target_shape)
                if spec is not None:
                    X.append(spec)
                    y.append(label)
                
                # Augmented Samples (Create 5 extra versions per file)
                for _ in range(5):
                    spec_aug = create_spectrogram(file_path, target_shape, augment=True)
                    if spec_aug is not None:
                        X.append(spec_aug)
                        y.append(label)
                    
    X = np.array(X)
    y = np.array(y)
    
    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    y_categorical = to_categorical(y_encoded, num_classes=2)
    
    return X, y_categorical, le.classes_

if __name__ == "__main__":
    # Example usage / Test
    # X, y, labels = load_dataset('data')
    # print(f"Loaded {len(X)} samples with labels: {labels}")
    pass
