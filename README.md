# Audio Watermarking

Hides a tone in audio where listeners are unlikely to notice it, then finds and classifies hidden watermarks using the short-time Fourier transform (STFT).

![Spectrum of the original and watermarked audio](images/spectrum.png)

## What it does

**Adds watermarks.** A quiet 20 kHz sine wave is nearly inaudible but shows clearly in the spectrum. A louder 440 Hz tone is included as an example of a bad, audible watermark.

**Classifies unknown watermarks.** Nine recordings carry one of three hidden patterns. The pipeline:

1. Computes the STFT and finds spectral peaks in each time frame.
2. Keeps the 19–20.7 kHz band, where normal audio has almost no energy.
3. Drops isolated peaks that have no neighbours in time and frequency.
4. Counts the ridge peaks and groups the files by that count.

The recovered frequency curves show the three patterns:

![Watermark frequency over time for each cluster](images/watermark_curves.png)

**Plots spectrograms.** Comparing where the watermark sits shows how a file was sped up or slowed down: resampling moves its frequency, while a pitch-preserving time stretch does not.

## Usage

```bash
pip install -r requirements.txt
```

```python
from watermarking import load_audio, add_good_watermark, extract_watermark_curve

audio, sr = load_audio("input.wav")
marked = add_good_watermark(audio, sr)
times, freqs = extract_watermark_curve("marked.wav")
```

A 20 kHz tone needs a sample rate above 40 kHz. The original recordings are not included.

## Limitations

The detection thresholds were tuned by hand for this dataset. Grouping splits the sorted counts into three equal parts, so it assumes groups of similar size.

---
Built for the Image Processing course (67829) at the Hebrew University of Jerusalem.
