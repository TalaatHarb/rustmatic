% FFT: a two-tone signal in the time domain and its amplitude spectrum
fs = 1000;                       % sampling rate in Hz
n = 1000;                        % number of samples
t = timevec(n, fs);              % 0, 1/fs, ..., (n-1)/fs
x = 1.0 * sin(2 * pi * 50 * t) + 0.5 * sin(2 * pi * 120 * t);

X = fft(x);                      % complex spectrum
f = rfftfreq(n, fs);             % frequency of each bin up to fs/2
amp = 2 * abs(X) / n;
amp = amp(1:length(f));          % keep the one-sided half

[a1, i1] = max(amp);
amp2 = amp;
amp2(i1) = 0;
[a2, i2] = max(amp2);
printf('strongest tone: %g Hz (amplitude %.2f)\n', f(i1), a1);
printf('second tone:    %g Hz (amplitude %.2f)\n', f(i2), a2);

subplot(2, 1, 1);
plot(t, x, 'b');
xlim([0, 0.1]);
title('Time domain');
xlabel('time (s)');
ylabel('amplitude');
grid on

subplot(2, 1, 2);
plot(f, amp, 'r');
xlim([0, 200]);
title('Frequency domain');
xlabel('frequency (Hz)');
ylabel('amplitude');
grid on

print('fft_spectrum.svg');
disp('wrote fft_spectrum.svg')
