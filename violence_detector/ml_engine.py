import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Flatten, Conv3D, MaxPooling3D, Dropout, Multiply, Lambda
from django.conf import settings

# Suppress TensorFlow logging
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Force CPU for stable local execution

# Slicing functions for Keras Lambda layers
def get_rgb(input_x):
    return input_x[..., :3]

def get_opt(input_x):
    return input_x[..., 3:5]

class ViolenceDetector:
    _instance = None
    _model = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(ViolenceDetector, cls).__new__(cls, *args, **kwargs)
        return cls._instance

    def __init__(self):
        # Prevent re-initialization
        if self._model is not None:
            return
        
        self.weights_path = os.path.join(
            os.path.dirname(settings.BASE_DIR), "Models", "keras_model.h5"
        )
        if not os.path.exists(self.weights_path):
            # Fallback path if directory structure varies
            self.weights_path = r"C:\Users\rajsh\Desktop\deepguard\Models\keras_model.h5"
            
        print(f"[ML Engine] Initializing model with weights from: {self.weights_path}")
        self._model = self._build_model()
        
        if os.path.exists(self.weights_path):
            try:
                self._model.load_weights(self.weights_path)
                print("[ML Engine] Model weights loaded successfully!")
            except Exception as e:
                print(f"[ML Engine] Failed to load model weights: {e}")
        else:
            print("[ML Engine] Warning: Pre-trained weights file not found! Predictions will use random weights.")

    def _build_model(self):
        inputs = Input(shape=(64, 224, 224, 5))

        rgb = Lambda(get_rgb, output_shape=None)(inputs)
        opt = Lambda(get_opt, output_shape=None)(inputs)

        # RGB Channel Branch
        rgb = Conv3D(16, kernel_size=(1,3,3), strides=(1,1,1), kernel_initializer='he_normal', activation='relu', padding='same')(rgb)
        rgb = Conv3D(16, kernel_size=(3,1,1), strides=(1,1,1), kernel_initializer='he_normal', activation='relu', padding='same')(rgb)
        rgb = MaxPooling3D(pool_size=(1,2,2))(rgb)

        rgb = Conv3D(16, kernel_size=(1,3,3), strides=(1,1,1), kernel_initializer='he_normal', activation='relu', padding='same')(rgb)
        rgb = Conv3D(16, kernel_size=(3,1,1), strides=(1,1,1), kernel_initializer='he_normal', activation='relu', padding='same')(rgb)
        rgb = MaxPooling3D(pool_size=(1,2,2))(rgb)

        rgb = Conv3D(32, kernel_size=(1,3,3), strides=(1,1,1), kernel_initializer='he_normal', activation='relu', padding='same')(rgb)
        rgb = Conv3D(32, kernel_size=(3,1,1), strides=(1,1,1), kernel_initializer='he_normal', activation='relu', padding='same')(rgb)
        rgb = MaxPooling3D(pool_size=(1,2,2))(rgb)

        rgb = Conv3D(32, kernel_size=(1,3,3), strides=(1,1,1), kernel_initializer='he_normal', activation='relu', padding='same')(rgb)
        rgb = Conv3D(32, kernel_size=(3,1,1), strides=(1,1,1), kernel_initializer='he_normal', activation='relu', padding='same')(rgb)
        rgb = MaxPooling3D(pool_size=(1,2,2))(rgb)

        # Optical Flow Branch
        opt = Conv3D(16, kernel_size=(1,3,3), strides=(1,1,1), kernel_initializer='he_normal', activation='relu', padding='same')(opt)
        opt = Conv3D(16, kernel_size=(3,1,1), strides=(1,1,1), kernel_initializer='he_normal', activation='relu', padding='same')(opt)
        opt = MaxPooling3D(pool_size=(1,2,2))(opt)

        opt = Conv3D(16, kernel_size=(1,3,3), strides=(1,1,1), kernel_initializer='he_normal', activation='relu', padding='same')(opt)
        opt = Conv3D(16, kernel_size=(3,1,1), strides=(1,1,1), kernel_initializer='he_normal', activation='relu', padding='same')(opt)
        opt = MaxPooling3D(pool_size=(1,2,2))(opt)

        opt = Conv3D(32, kernel_size=(1,3,3), strides=(1,1,1), kernel_initializer='he_normal', activation='relu', padding='same')(opt)
        opt = Conv3D(32, kernel_size=(3,1,1), strides=(1,1,1), kernel_initializer='he_normal', activation='relu', padding='same')(opt)
        opt = MaxPooling3D(pool_size=(1,2,2))(opt)

        opt = Conv3D(32, kernel_size=(1,3,3), strides=(1,1,1), kernel_initializer='he_normal', activation='sigmoid', padding='same')(opt)
        opt = Conv3D(32, kernel_size=(3,1,1), strides=(1,1,1), kernel_initializer='he_normal', activation='sigmoid', padding='same')(opt)
        opt = MaxPooling3D(pool_size=(1,2,2))(opt)

        # Fusion & Spatiotemporal Pooling
        x = Multiply()([rgb, opt])
        x = MaxPooling3D(pool_size=(8,1,1))(x)

        # Merging Blocks
        x = Conv3D(64, kernel_size=(1,3,3), strides=(1,1,1), kernel_initializer='he_normal', activation='relu', padding='same')(x)
        x = Conv3D(64, kernel_size=(3,1,1), strides=(1,1,1), kernel_initializer='he_normal', activation='relu', padding='same')(x)
        x = MaxPooling3D(pool_size=(2,2,2))(x)

        x = Conv3D(64, kernel_size=(1,3,3), strides=(1,1,1), kernel_initializer='he_normal', activation='relu', padding='same')(x)
        x = Conv3D(64, kernel_size=(3,1,1), strides=(1,1,1), kernel_initializer='he_normal', activation='relu', padding='same')(x)
        x = MaxPooling3D(pool_size=(2,2,2))(x)

        x = Conv3D(128, kernel_size=(1,3,3), strides=(1,1,1), kernel_initializer='he_normal', activation='relu', padding='same')(x)
        x = Conv3D(128, kernel_size=(3,1,1), strides=(1,1,1), kernel_initializer='he_normal', activation='relu', padding='same')(x)
        x = MaxPooling3D(pool_size=(2,3,3))(x)

        # Fully Connected Layers
        x = Flatten()(x)
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.2)(x)
        x = Dense(32, activation='relu')(x)

        pred = Dense(2, activation='softmax')(x)
        return Model(inputs=inputs, outputs=pred)

    def _normalize(self, data):
        mean = np.mean(data)
        std = np.std(data)
        return (data - mean) / (std + 1e-6)

    def _get_optical_flow(self, rgb_frames):
        gray_video = []
        for i in range(len(rgb_frames)):
            img = cv2.cvtColor(rgb_frames[i], cv2.COLOR_RGB2GRAY)
            gray_video.append(np.reshape(img, (224, 224, 1)))

        flows = []
        for i in range(0, len(rgb_frames) - 1):
            flow = cv2.calcOpticalFlowFarneback(
                gray_video[i], gray_video[i+1], None, 0.5, 3, 15, 3, 5, 1.2, cv2.OPTFLOW_FARNEBACK_GAUSSIAN
            )
            # Eliminate camera movement by mean subtraction
            flow[..., 0] -= np.mean(flow[..., 0])
            flow[..., 1] -= np.mean(flow[..., 1])
            
            # Robust Noise-Floor Filter:
            # If the peak-to-peak movement range of a channel is sub-pixel (e.g. < 0.5px),
            # it is noise rather than human motion. Clamp to exactly zero to avoid MinMax amplification.
            range_x = np.max(flow[..., 0]) - np.min(flow[..., 0])
            range_y = np.max(flow[..., 1]) - np.min(flow[..., 1])
            
            if range_x < 0.5:
                flow[..., 0] = np.zeros_like(flow[..., 0])
            else:
                flow[..., 0] = cv2.normalize(flow[..., 0], None, 0, 255, cv2.NORM_MINMAX)
                
            if range_y < 0.5:
                flow[..., 1] = np.zeros_like(flow[..., 1])
            else:
                flow[..., 1] = cv2.normalize(flow[..., 1], None, 0, 255, cv2.NORM_MINMAX)
                
            flows.append(flow)
            
        # Pad the final frame flow with zero values
        flows.append(np.zeros((224, 224, 2)))
        return np.array(flows, dtype=np.float32)

    def analyze_video(self, video_path, output_visuals_dir=None, progress_callback=None):
        """
        Reads, extracts, preprocesses and performs inference on the video.
        Optionally saves 6 sample frames and their corresponding optical flow heatmaps.
        """
        if progress_callback:
            progress_callback("Extracting video frames...", 10)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Failed to open video file: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            raise ValueError("Video has zero or invalid frames.")

        # Uniformly sample 64 frames across the video length
        indices = np.linspace(0, total_frames - 2, 64, dtype=int)
        
        frames = []
        raw_frames_map = {}  # Keep original frames for visual export
        
        for i, idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            success, frame = cap.read()
            if not success:
                # If frame cannot be read, fall back to last successful frame or zero frame
                if len(frames) > 0:
                    frame = frames[-1].copy()
                else:
                    frame = np.zeros((224, 224, 3), dtype=np.uint8)
            else:
                frame = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            frames.append(frame)
            raw_frames_map[i] = frame.copy()

        cap.release()
        frames = np.array(frames, dtype=np.float32)

        if progress_callback:
            progress_callback("Calculating Farneback dense optical flows...", 40)

        # Compute optical flows
        flows = self._get_optical_flow(np.uint8(frames))

        # Generate and save visuals for the premium UI
        visuals_filenames = []
        if output_visuals_dir:
            os.makedirs(output_visuals_dir, exist_ok=True)
            # Pick 6 evenly spread indexes to represent the video timeline
            visual_indices = [2, 14, 26, 38, 50, 62]
            
            for i, idx in enumerate(visual_indices):
                rgb_img = raw_frames_map[idx]
                flow_vec = flows[idx]
                
                # Compute optical flow magnitude & direction for a Sci-Fi glow effect
                magnitude, angle = cv2.cartToPolar(flow_vec[..., 0], flow_vec[..., 1])
                max_mag = np.max(magnitude)
                if max_mag < 0.1:
                    mag_normalized = np.zeros_like(magnitude, dtype=np.uint8)
                else:
                    mag_normalized = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                flow_heatmap = cv2.applyColorMap(mag_normalized, cv2.COLORMAP_JET)
                
                # Convert original RGB back to BGR for OpenCV save
                rgb_bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
                
                rgb_filename = f"frame_{i}.jpg"
                flow_filename = f"flow_{i}.jpg"
                
                cv2.imwrite(os.path.join(output_visuals_dir, rgb_filename), rgb_bgr)
                cv2.imwrite(os.path.join(output_visuals_dir, flow_filename), flow_heatmap)
                
                visuals_filenames.append({
                    "rgb": rgb_filename,
                    "flow": flow_filename
                })

        if progress_callback:
            progress_callback("Running spatiotemporal network prediction...", 75)

        # Normalize components independently
        normalized_frames = self._normalize(frames)
        normalized_flows = self._normalize(flows)

        # Assemble full input tensor [1, 64, 224, 224, 5]
        input_tensor = np.zeros((1, 64, 224, 224, 5), dtype=np.float32)
        input_tensor[0, ..., :3] = normalized_frames
        input_tensor[0, ..., 3:] = normalized_flows

        # Perform inference
        prediction = self._model.predict(input_tensor)
        
        # prediction[0][0] = Fight/Violence, prediction[0][1] = NonFight/Non-Violence
        violence_prob = float(prediction[0][0])
        non_violence_prob = float(prediction[0][1])

        if progress_callback:
            progress_callback("Generating analysis classification report...", 100)

        return {
            "violence_probability": violence_prob,
            "non_violence_probability": non_violence_prob,
            "visuals": visuals_filenames
        }

# Global singleton instance for warming Django runtime startup
detector_instance = None

def get_detector():
    global detector_instance
    if detector_instance is None:
        detector_instance = ViolenceDetector()
    return detector_instance
