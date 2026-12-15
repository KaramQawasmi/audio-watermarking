import numpy as np
import librosa
import librosa.display
from scipy.signal import find_peaks
import matplotlib.pyplot as plt

N_FFT = 2048 #best for frequency resolution/ time resolution trade-off
HOP = 512 #standard window hop size

##thresholds and parameters for peak and ridge detection

HF_MIN = 19000.0 #human hearing limit up to 18kHz, watermark above that
HF_MAX = 20700.0

PK_HEIGHT = 1e-3 #adjusted for better peak detection
PK_PROM = 1e-3 #peaks prominence

T_NEIGH = 0.05      # seconds # time neighborhood
F_NEIGH = 100.0     # Hz # frequency neighborhood

RIDGE_PROM = 1000.0 #minimum prominence of ridge peaks
RIDGE_DIST = 140 #minimum distance between ridge peaks
RIDGE_HMIN = 19000.0 #minimum height of ridge peaks
RIDGE_HMAX = 20190.0 #maximum height of ridge peaks

############################ helper functions  ############################

# Load an audio file
def load_audio(file_path, sr=None):
    audio, sr = librosa.load(file_path, sr=sr, mono=True)
    return audio,sr

#################task 1 helpers
def add_watermark(audio, sr, watermark_freq, amplitude):
    audio = audio.astype(np.float32)
    t = np.arange(len(audio)) / sr
    watermark = amplitude * np.sin(2 * np.pi * watermark_freq * t)
    watermarked_audio = audio + watermark
    return watermarked_audio

def add_good_watermark(audio, sr):
    return add_watermark(audio, sr, watermark_freq=20000, amplitude=0.01)

def add_bad_watermark(audio, sr):
    return add_watermark(audio, sr, watermark_freq=440, amplitude=0.1)
###################


################general helpers
def compute_stft_magnitude(y, n_fft=N_FFT, hop_length=HOP, sr=None):
    S = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    Sm = np.abs(S)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    times = librosa.frames_to_time(np.arange(Sm.shape[1]), sr=sr, hop_length=hop_length)
    return Sm,freqs,times

def extract_watermark_curve(path,
                            sr_target=None,
                            f_min=HF_MIN,
                            f_max=HF_MAX,
                            n_fft=N_FFT,
                            hop_length=HOP,
                            mag_threshold_factor=0.3):
    """
    Returns times and frequencies of the high-frequency watermark ridge.

    We:
    - compute STFT
    - keep only [f_min, f_max]
    - in each time frame, take the freq bin with max magnitude
    - optionally mask out very weak frames
    """
    y, sr = load_audio(path, sr_target)

    # STFT magnitude
    S = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    Sm = np.abs(S)

    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    times = librosa.frames_to_time(
        np.arange(Sm.shape[1]), sr=sr, hop_length=hop_length
    )

    # keep only the high-frequency band
    band_mask = (freqs >= f_min) & (freqs <= f_max)
    if not np.any(band_mask):
        return np.array([]), np.array([])

    Sm_band = Sm[band_mask, :]          # shape: (n_band_freqs, n_frames)
    freqs_band = freqs[band_mask]

    # for each time frame, take the frequency with maximum magnitude
    idx_max = np.argmax(Sm_band, axis=0)                 # length n_frames
    f_curve = freqs_band[idx_max]                        # length n_frames
    mag_max = Sm_band[idx_max, np.arange(Sm_band.shape[1])]

    # optional: throw away very weak frames (where the tone is basically absent)
    thr = mag_threshold_factor * np.max(mag_max)
    valid = mag_max >= thr

    return times[valid], f_curve[valid]
################################



##########task 2 helpers
## Extract feature from audio file
def extract_feature(path, sr_target=None):

    y, sr = load_audio(path,sr_target)
    Sm, freqs, times = compute_stft_magnitude(y, sr=sr)

    pf, pt = [], []
    for t_idx in range(Sm.shape[1]):
        spectrum = Sm[:, t_idx]
        peaks, _ = find_peaks(spectrum, height=PK_HEIGHT, prominence=PK_PROM)
        for p in peaks:
            pf.append(freqs[p])
            pt.append(times[t_idx])

    if not pf:
        return 0

    pf = np.array(pf)
    pt = np.array(pt)

    mask = (pf >= HF_MIN) & (pf <= HF_MAX)
    pf = pf[mask]
    pt = pt[mask]
    if not len(pf):
        return 0

    cf, ct = [], []
    for i in range(len(pt)):
        dt = np.abs(pt - pt[i])
        df = np.abs(pf - pf[i])
        neighbors = (dt <= T_NEIGH) & (df <= F_NEIGH)
        if np.sum(neighbors) > 1:
            ct.append(pt[i])
            cf.append(pf[i])

    if not cf:
        return 0

    cf = np.array(cf)

    ridge_peaks, _ = find_peaks(
        cf,
        prominence=RIDGE_PROM,
        distance=RIDGE_DIST,
        height=(RIDGE_HMIN, RIDGE_HMAX),
    )
    return len(ridge_peaks)

## Cluster counts into 3 clusters
def cluster_counts(counts, k=3):
    counts = np.array(counts, dtype=float)
    sorted_counts = np.sort(counts)
    chunks = np.array_split(sorted_counts, k)
    reps = np.array([np.median(c) for c in chunks])

    bounds = [(reps[i] + reps[i + 1]) / 2.0 for i in range(k - 1)]

    def classify(x):
        for i, b in enumerate(bounds):
            if x <= b:
                return i
        return k - 1

    labels = np.array([classify(x) for x in counts])
    return labels

###############################


# Plot spectrogram
def plot_spectrogram(path, ax, sr_target=None, n_fft=2048, hop_length=512):
    # Load audio
    y, sr = load_audio(path, sr_target)

    # STFT -> magnitude -> dB
    S = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    S_mag = np.abs(S)
    S_mag = np.log1p(S_mag)
    S_db = librosa.amplitude_to_db(S_mag, ref=np.max)

    # Time and frequency axes
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    times = librosa.frames_to_time(
        np.arange(S_mag.shape[1]), sr=sr, hop_length=hop_length
    )


    im = librosa.display.specshow(
        S_db,
        x_coords=times,
        y_coords=freqs,
        x_axis='time',
        y_axis='linear',
        cmap='viridis',
        ax=ax
    )
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Frequency [Hz]")
    return im



############################ TASK 1 ############################

## We want to load an audio file, add a good watermark to it, and a bad watermark to it.

def task1():
    audio, sr = load_audio("Task1/task1.wav", sr=None)
    good = add_good_watermark(audio, sr)
    bad = add_bad_watermark(audio, sr)
    return good, bad


############################ TASK 2 ############################

# We want to cluster a set of already watermarked audio files into 3 categories

def task2():
    paths = librosa.util.find_files("Task2", ext="wav", recurse=False)
    counts = [extract_feature(p) for p in paths]
    labels = cluster_counts(counts, k=3)
    return labels


############################ TASK 3 ############################

def task3(
    path,
    sr_target=None,
    n_fft=2048,
    hop_length=512,
    cmap="magma",
    title=None,
):

    # 1. Load audio (mono)
    y, sr = librosa.load(path, sr=sr_target, mono=True)

    # 2. STFT -> magnitude
    Sm, _, _ = compute_stft_magnitude(y, n_fft=n_fft, hop_length=hop_length, sr=sr)

    # 3. Log-compress in dB
    S_db = librosa.amplitude_to_db(Sm, ref=np.max)

    # 4. Plot
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(
        S_db,
        sr=sr,
        hop_length=hop_length,
        x_axis='time',
        y_axis='hz',
        cmap=cmap,
    )
    plt.colorbar(format="%+2.0f dB", label="Magnitude (dB)")
    if title is None:
        title = f"Log Spectrogram (dB): {path}"
    plt.title(title)
    plt.tight_layout()
    plt.savefig("log_spectrogram1.png")
    plt.show()
