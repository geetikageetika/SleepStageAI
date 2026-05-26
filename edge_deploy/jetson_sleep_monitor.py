import time
import numpy as np

def run_sleep_monitor():
    print("Starting SleepStageAI real-time sleep stage clinical monitor simulator...")
    print("Streaming EEG data from active channels: Fpz-Cz, ROC-LOC...")
    
    stages = ['Wake (W)', 'Stage N1', 'Stage N2', 'Stage N3 (Deep)', 'REM Sleep']
    
    for i in range(5):
        time.sleep(1.0)
        stage = np.random.choice(stages, p=[0.2, 0.1, 0.4, 0.2, 0.1])
        print(f"[Sleep Stage Monitor] Time: {i*30}s | Stage: {stage:15s} | Confidence: {np.random.uniform(85, 99):.2f}%")

if __name__ == "__main__":
    run_sleep_monitor()