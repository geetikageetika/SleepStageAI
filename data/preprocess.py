import numpy as np
import scipy.signal as signal

class SleepEEGPreprocessor:
    def __init__(self, fs=100):
        self.fs = fs

    def bandpass_filter(self, x, lowcut=0.3, highcut=35.0):
        nyq = 0.5 * self.fs
        low = lowcut / nyq
        high = highcut / nyq
        b, a = signal.butter(4, [low, high], btype='band')
        return signal.filtfilt(b, a, x)

    def compute_welch_psd(self, x):
        freqs, psd = signal.welch(x, fs=self.fs, nperseg=self.fs * 4)
        return freqs, psd

    def extract_sleep_bands(self, freqs, psd):
        # EEG bands
        delta = np.sum(psd[(freqs >= 0.5) & (freqs < 4)])
        theta = np.sum(psd[(freqs >= 4) & (freqs < 8)])
        alpha = np.sum(psd[(freqs >= 8) & (freqs < 12)])
        beta = np.sum(psd[(freqs >= 12) & (freqs < 30)])
        
        # Insomnia features (channel ROC-LOC spectral power ratios as per Dr. Srivastava's work)
        theta_alpha_ratio = theta / (alpha + 1e-6)
        delta_beta_ratio = delta / (beta + 1e-6)
        
        total_power = delta + theta + alpha + beta + 1e-6
        return np.array([
            delta / total_power,
            theta / total_power,
            alpha / total_power,
            beta / total_power,
            theta_alpha_ratio,
            delta_beta_ratio
        ])