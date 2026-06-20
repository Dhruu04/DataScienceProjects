# Project 25: Gravitational Wave Matched Filter Denoising

This project simulates the detection of gravitational waves (GWs) from a binary black hole merger (similar to GW150914) embedded in detector noise. It builds an inspiral chirp waveform simulator, shapes Gaussian white noise using a typical LIGO instrument Power Spectral Density (PSD) profile, implements an optimal frequency-domain matched filter, computes the binary system's chirp mass, and performs a Short-Time Fourier Transform (STFT) spectrogram analysis.

---

## 1. Physical and Mathematical Formulations

### 1.1 Newtonian Inspiral Chirp Waveform
During the inspiral phase of a compact binary coalescence, gravitational wave strain $h(t)$ is modeled as:
$$h(t) = A(t) \cos(\Phi(t))$$
Under the Newtonian approximation (post-Newtonian order 0), the amplitude $A(t)$ and phase $\Phi(t)$ are analytical functions of the time to coalescence $\tau = t_c - t$:
* **Instantaneous Frequency**:
 $$f(t) = f_{\text{low}} \left( 1 - \frac{t}{t_c} \right)^{-3/8}$$
* **Phase**:
 $$\Phi(t) = -2\pi f_{\text{low}} \left(\frac{8 t_c}{5}\right) \left( 1 - \frac{t}{t_c} \right)^{5/8} + \Phi_0$$
* **Amplitude**:
 $$A(t) = A_0 \left( 1 - \frac{t}{t_c} \right)^{-1/4}$$
where $f_{\text{low}}$ is the lower frequency cutoff of the detector band (e.g., $30$ Hz), and $t_c$ is the merger time.

### 1.2 Colored Noise and Power Spectral Density (PSD)
Interferometers like LIGO suffer from multiple noise sources (seismic noise at low frequencies, thermal noise at mid frequencies, and shot noise at high frequencies). We model this using a standard design curve Power Spectral Density $S_n(f)$:
$$S_n(f) \propto \left( \frac{100}{f} \right)^3 + \left( \frac{f}{150} \right)^2 + 1.5$$

### 1.3 Optimal Frequency-Domain Matched Filtering (Wiener Filter)
The optimal filter to detect a known template waveform $h(t)$ in colored Gaussian noise is the frequency-domain cross-correlation weighted by the noise PSD:
$$\tilde{z}(f) = \frac{\tilde{d}(f) \tilde{h}^*(f)}{S_n(f)}$$
where:
* $\tilde{d}(f)$ is the Fourier transform of the raw detector strain data.
* $\tilde{h}^*(f)$ is the complex conjugate of the Fourier transform of the template.
* $S_n(f)$ is the one-sided PSD.

We compute the time-domain Signal-to-Noise Ratio (SNR) by taking the inverse Fourier transform:
$$z(t) = \mathcal{F}^{-1} \left( \frac{4 \tilde{d}(f) \tilde{h}^*(f)}{S_n(f)} \right) \cdot \frac{1}{\sigma}$$
where the template normalization factor $\sigma$ is:
$$\sigma = \sqrt{\int_0^{\infty} \frac{4 |\tilde{h}(f)|^2}{S_n(f)} df}$$

The peak of $z(t)$ indicates the exact epoch of coalescence $t_c$, and its value gives the signal-to-noise ratio. An SNR peak $> 5.0$ is generally considered a highly significant detection in matched-filter pipelines.

### 1.4 Chirp Mass & Individual Black Hole Masses
The chirp mass $\mathcal{M}$ characterizes the rate of frequency change during inspiral:
$$\mathcal{M} = \frac{(M_1 M_2)^{3/5}}{(M_1 + M_2)^{1/5}} = \frac{c^3}{G} \left( \frac{5}{96} \pi^{-8/3} f(t)^{-11/3} \frac{df}{dt} \right)^{3/8}$$
Assuming a symmetric binary system ($M_1 = M_2$), we estimate the individual component masses as:
$$M_1 = M_2 \approx 2^{1/5} \mathcal{M} \approx 1.15 \mathcal{M}$$

---

## 2. Structure of Outputs

All generated analytics are stored in the `outputs/` folder:
* `gravitational_wave_report.txt`: Operations report documenting peak SNR, detected merger time, estimated chirp mass in solar masses, and individual black hole masses.
* `matched_filter_detection.png`: 2-panel chart showing:
 1. The raw noisy strain vs the clean template wave in time-domain.
 2. The matched filter SNR profile over time, showcasing the sharp detection peak at $t_c$.
* `spectrogram_chirp_analysis.png`: Heatmaps comparing:
 1. The spectrogram of the noisy raw data (completely obscured by noise).
 2. The spectrogram of the clean template showing the classic "chirp hook" frequency sweep up to coalescence.

---

## 3. How to Run
Run the script using Python:
```bash
python main.py
```
Check `outputs/` for the generated strain plots and spectrograms.
