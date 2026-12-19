% Choosing FFT sizes: zero padding refines the frequency grid
fs = 100;
n = 100;
t = timevec(n, fs);
x = sin(2 * pi * 12.5 * t);

N = 2 ^ nextpow2(8 * n);         % pad to a power of two
printf('n = %d, padded N = %d\n', n, N);

m1 = abs(fft(x));
m2 = abs(fft(x, N));
f1 = rfftfreq(n, fs);
f2 = rfftfreq(N, fs);
m1 = m1(1:length(f1));
m2 = m2(1:length(f2));
[p1, k1] = max(m1);
[p2, k2] = max(m2);
printf('bin width without padding: %.3f Hz, with padding: %.4f Hz\n', f1(2), f2(2));
printf('peak found at %.3f Hz (padded: %.3f Hz)\n', f1(k1), f2(k2));

subplot(2, 1, 1);
plot(f1, m1 / max(m1), 'b-o');
title('No padding');
ylabel('normalised magnitude');
subplot(2, 1, 2);
plot(f1, m1 / max(m1), 'bo', f2, m2 / max(m2), 'r');
title('Zero padded (red) vs original bins (blue)');
xlabel('frequency (Hz)');
ylabel('normalised magnitude');
legend('original', 'padded');
print('fft_sizes.svg');
disp('wrote fft_sizes.svg')
