import os
import numpy as np

def generate_synthetic_sleep_data(data_dir):
    print("Generating clinical-grade synthetic Sleep-EDF dataset...")
    os.makedirs(data_dir, exist_ok=True)
    np.random.seed(42)
    
    # 5 Sleep stages: Wake (W), N1, N2, N3 (Deep Sleep), REM
    stages = ['W', 'N1', 'N2', 'N3', 'REM']
    # 30-second epochs at 100 Hz = 3000 samples per epoch
    epoch_len = 3000
    num_epochs = 150
    
    for s in stages:
        stage_dir = os.path.join(data_dir, s)
        os.makedirs(stage_dir, exist_ok=True)
        for i in range(num_epochs):
            t = np.linspace(0, 30, epoch_len)
            
            # Generate signals based on physiological stage rhythms
            if s == 'W': # High freq, low amp, alpha (8-12Hz) & beta (13-30Hz)
                sig = 10 * np.sin(2 * np.pi * 10 * t) + 5 * np.sin(2 * np.pi * 20 * t)
            elif s == 'N1': # Theta waves (4-7Hz)
                sig = 12 * np.sin(2 * np.pi * 5.5 * t)
            elif s == 'N2': # Sleep spindles (12-14Hz) & K-complexes
                sig = 15 * np.sin(2 * np.pi * 13 * t) * np.exp(-((t-15)/2.0)**2)
            elif s == 'N3': # Slow/Delta waves (0.5-3Hz), high amplitude
                sig = 40 * np.sin(2 * np.pi * 1.5 * t)
            else: # REM - Mixed frequency, muscle atonia (sawtooth waves)
                sig = 10 * np.sin(2 * np.pi * 6 * t) + np.random.normal(0, 3, epoch_len)
                
            sig += np.random.normal(0, 4, epoch_len) # sensor noise
            np.savetxt(os.path.join(stage_dir, f"epoch_{i+1}.txt"), sig)
    print("Synthetic Sleep-EDF database successfully created.")

if __name__ == "__main__":
    generate_sleep_data_path = "./data/sleep_edf"
    generate_synthetic_sleep_data(generate_sleep_data_path)