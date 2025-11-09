import numpy as np
datat = np.loadtxt('data.txt')

# 1.Take a look at the data:
import matplotlib.pyplot as plt
import seaborn as sns
sns.set(font_scale = 1.2)

# Define sampling frequency and time vector
sf = 100. # Hz
time = np.arange(datat.size) / sf

# Plot the signal
fig, ax = plt.subplots(1, 1, figsize=(12, 4))
plt.plot(time, datat, lw=1.5, color='k')
plt.xlabel('Time (s)')
plt.ylabel('Voltage (mV)')
plt.xlim([time.min(), time.max()])
plt.title('N3 sleep EEG data (F3)')
sns.despine()
plt.show()



# 2.Compute and plot Welch's periodogram:
from scipy import signal

# Define window length (4 seconds)
win = 4 * sf
freqs, psd = signal.welch(datat, sf, nperseg=win)
# The freqs vector contains the x-axis (frequency bins),
# and the psd vector contains the y-axis (power spectral density).

# Plot the power spectrum
sns.set(font_scale=1.2, style='white')
plt.figure(figsize=(8, 4))
plt.plot(freqs, psd, color='k', lw=2)
plt.xlabel('Frequency (Hz)')
plt.ylabel('Power spectral density (uV^2 / Hz)')
plt.ylim([0, psd.max() * 1.1])
plt.title("Welch's periodogram")
plt.xlim([0, freqs.max()])
sns.despine()
plt.show()


# 3.Highlight the delta band (0.5-4 Hz) in the power spectrum:
# Define delta lower and upper limits
low, high = 0.5, 4

# Find intersecting values in frequency vector
idx_delta = np.logical_and(freqs >= low, freqs <= high)

# Plot the power spectral density and fill the delta area
plt.figure(figsize=(7, 4))
plt.plot(freqs, psd, lw=2, color='k')
plt.fill_between(freqs, psd, where=idx_delta, color='skyblue')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Power spectral density (uV^2 / Hz)')
plt.xlim([0, 10])
plt.ylim([0, psd.max() * 1.1])
plt.title("Welch's periodogram")
sns.despine()
plt.show()



# 4.Compute the absolute power in the delta band:
from scipy.integrate import simpson
# We are using the composite Simpson's rule to approximate the integral
# (As there is no closed-form formula to integrate this area, we need to approximate it)

# Frequency resolution
freq_res = freqs[1] - freqs[0]  # = 1 / 4 = 0.25

# Compute the absolute power by approximating the area under the curve
delta_power = simpson(psd[idx_delta], dx=freq_res)
print('Absolute delta power: %.3f uV^2' % delta_power)




# 5.Compute the relative power in the delta band:
# Relative delta power (expressed as a percentage of total power)
total_power = simpson(psd, dx=freq_res)
delta_rel_power = delta_power / total_power
print('Relative delta power: %.3f' % delta_rel_power)





# 6.Generalization function:
def bandpower(data, sf, band, window_sec=None, relative=False):
    """Compute the average power of the signal x in a specific frequency band.

    Parameters
    ----------
    data : 1d-array
        Input signal in the time-domain.
    sf : float
        Sampling frequency of the data.
    band : list
        Lower and upper frequencies of the band of interest.
    window_sec : float
        Length of each window in seconds.
        If None, window_sec = (1 / min(band)) * 2
    relative : boolean
        If True, return the relative power (= divided by the total power of the signal).
        If False (default), return the absolute power.

    Return
    ------
    bp : float
        Absolute or relative band power.
    """
    from scipy.signal import welch
    from scipy.integrate import simpson
    band = np.asarray(band)
    low, high = band

    # Define window length
    if window_sec is not None:
        nperseg = window_sec * sf
    else:
        nperseg = (2 / low) * sf

    # Compute the modified periodogram (Welch)
    freqs, psd = welch(data, sf, nperseg=nperseg)

    # Frequency resolution
    freq_res = freqs[1] - freqs[0]

    # Find closest indices of band in frequency vector
    idx_band = np.logical_and(freqs >= low, freqs <= high)

    # Integral approximation of the spectrum using Simpson's rule.
    bp = simpson(psd[idx_band], dx=freq_res)

    if relative:
        bp /= simpson(psd, dx=freq_res)
    return bp

# Example of using the bandpower function
# Compute delta/beta ratio (index of slow-wave sleep quality    )

# Define the duration of the window to be 4 seconds
win_sec = 4

# Delta/beta ratio based on the absolute power
db = bandpower(datat, sf, [0.5, 4], win_sec) / bandpower(datat, sf, [12, 30], win_sec)

# Delta/beta ratio based on the relative power
db_rel = bandpower(datat, sf, [0.5, 4], win_sec, True) / bandpower(datat, sf, [12, 30], win_sec, True)

print('Delta/beta ratio (absolute): %.3f' % db)
print('Delta/beta ratio (relative): %.3f' % db_rel)


# 7.*Self-Development: Using MNE's built-in function to compute PSD:
from mne.time_frequency import psd_array_welch


datat = np.loadtxt('data.txt')
sns.set(font_scale = 1.2)
sfreq = 100. # Hz
time = np.arange(datat.size) / sfreq
win = 400 # 4 seconds

psds, freqs = psd_array_welch(
    datat, 
    sfreq=sfreq, 
    n_fft=win * 4, # 零补充至窗口长度的四倍 频率网格更密，视觉更顺滑，但不降低方差、不提高分辨率本质
    n_overlap=win//2, 
    n_per_seg=win)


sns.set(font_scale=1.2, style='white')
plt.figure(figsize=(8, 4))
plt.plot(freqs, psds, color='k', lw=2)
plt.xlabel('Frequency (Hz)')
plt.ylabel('Power spectral density (uV^2 / Hz)')
plt.ylim([0, psds.max() * 1.1])
plt.title("Welch's periodogram")
plt.xlim([0, freqs.max()])
sns.despine()
plt.show()

# 8. Using the multitaper method to compute PSD:
