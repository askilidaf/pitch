# %%
import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf

N = 2048
H = N//4

def to_mono(samples):
    return samples.mean(axis=1) if samples.ndim > 1 else samples

def frame_signal(signal, frame_length, hop_length):
    num_frames = 1 + (len(signal) - frame_length) // hop_length
    frames = []
    for m in range(num_frames):
        start = hop_length * m
        frames.append(signal[start:start+frame_length])
    return np.array(frames)

def hann_window(length):
    n = np.arange(length)
    return 0.5 * (1 - np.cos(2 * np.pi * n / length))

def stft(signal, frame_length=N, hop_length=H):
    frames = frame_signal(to_mono(signal), frame_length, hop_length)
    windowed = frames * hann_window(frame_length)
    return np.fft.rfft(windowed, axis=1)

def amplitude_db(spectrum, frame_length=N):
    amplitude = np.abs(spectrum) * 4/frame_length
    amplitude = np.maximum(amplitude, 1e-5)
    return 20 * np.log10(amplitude)

def refine_peak(frame, k):
    a, b, c = frame[k-1], frame[k], frame[k+1]
    return (a-c) / (a-2*b+c) / 2

def track_pitch(signal, sample_rate):
    levels = amplitude_db(stft(signal))
    pitches = []
    for frame in levels:
        k = np.argmax(frame)
        p = refine_peak(frame, k)
        pitches.append((k+p) * sample_rate / N)
    return np.array(pitches)

def difference(frame, max_lag):
    W = len(frame) - max_lag
    d = np.zeros(max_lag)
    for lag in range(max_lag):
        original = frame[:W]
        shifted = frame[lag:lag+W]
        d[lag] = sum((original - shifted) ** 2)
    return d

def normalize_difference(d):
    result = np.ones(len(d))
    for lag in range(1, len(d)):
        average = np.mean(d[1:lag+1])
        result[lag] = d[lag] / average
    return result

def find_period(d_norm, cutoff=0.1):
    for lag in range(1, len(d_norm)-1):
        if d_norm[lag] < cutoff and d_norm[lag+1] >= d_norm[lag]:
            return lag
    return None

def yin_pitch(frame, sample_rate, max_lag=700):
    d = difference(frame, max_lag)
    d_norm = normalize_difference(d)
    period = find_period(d_norm)
    if period is None:
        return np.nan
    p = refine_peak(d_norm, period)
    return sample_rate / (period + p)

def track_yin(signal, sample_rate):
    frames = frame_signal(signal, N, H)
    return np.array([yin_pitch(frame, sample_rate) for frame in frames])


sample_rate = 44100
t = np.arange(sample_rate) / sample_rate
f = 220

signal = (0.3 * np.sin(2 * np.pi * f * t)
        + 0.6 * np.sin(2 * np.pi * 2*f * t)
        + 0.2 * np.sin(2 * np.pi * 3*f * t))

times = (np.arange(1 + (len(signal) - N) // H) * H + N/2) / sample_rate

plt.figure()
plt.plot(times, track_pitch(signal, sample_rate), ".", label="FFT peak")
plt.plot(times, track_yin(signal, sample_rate), ".", label="YIN")
plt.ylim(0, 600)
plt.xlabel("Time (s)")
plt.ylabel("Pitch (Hz)")
plt.legend()
plt.show()

plt.savefig("octave_error.png", dpi=150)

# %%
