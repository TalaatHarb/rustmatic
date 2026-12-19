% FFT low-pass filter: compare the noisy, clean and filtered signals
fs = 500;
n = 500;
t = timevec(n, fs);
clean = sin(2 * pi * 5 * t);
noisy = clean + 0.6 * sin(2 * pi * 90 * t) + 0.2 * randn(1, n);

X = fft(noisy);
f = fftfreq(n, fs);              % signed frequencies in FFT order
keep = abs(f) <= 20;             % zero out everything above 20 Hz
filtered = ifft(X .* keep);

err_before = sqrt(mean((noisy - clean) .^ 2));
err_after = sqrt(mean((filtered - clean) .^ 2));
printf('rms error before: %.3f, after: %.3f\n', err_before, err_after);
if err_after < err_before / 3
  disp('filter removed most of the noise')
end

% Several series in one graph for comparison
plot(t, noisy, 'c', t, clean, 'k', t, filtered, 'r');
xlim([0, 0.5]);
title('Low-pass filtering with the FFT');
xlabel('time (s)');
ylabel('amplitude');
legend('noisy', 'clean', 'filtered');
grid on
print('fft_filter.svg');
figure
fshift = fftshift(f);
magshift = abs(fftshift(X));
plot(fshift, magshift, 'b');
title('Centred two-sided spectrum of the noisy signal');
xlabel('frequency (Hz)');
ylabel('magnitude');
print('fft_filter_spectrum.svg');
disp('wrote fft_filter.svg and fft_filter_spectrum.svg')
