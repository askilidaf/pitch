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

sample_rate = 44100
t = np.arange(sample_rate) / sample_rate
signal = np.where(t < 0.5,
                  np.sin(2 * np.pi * 440 * t),
                  np.sin(2 * np.pi * 660 * t))

pitches = track_pitch(signal, sample_rate)
times = (np.arange(len(pitches)) * H + N/2) / sample_rate

plt.plot(times, pitches, ".")
plt.xlabel("Time (s)")
plt.ylabel("Pitch (Hz)")
plt.ylim(0, 1000)
plt.show()

"""
samples, sample_rate = sf.read("chords.wav")

signal = to_mono(samples)
spectrum = stft(signal)

num_frames, num_bins = spectrum.shape
frequencies = np.arange(num_bins) * sample_rate / N
times = (np.arange(num_frames) * H + N/2) / sample_rate

plt.pcolormesh(times, frequencies, amplitude_db(spectrum).T,
               cmap="magma", vmin=-80, vmax=0)
plt.ylim(0, 4000)
plt.xlabel("Time (s)")
plt.ylabel("Frequency (Hz)")
plt.colorbar(label="dB")
plt.show()
"""

# %%
