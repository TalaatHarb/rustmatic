% Complex numbers: phase of a spectrum and a round trip through the FFT
z = 3 + 4i;
printf('|z| = %g, angle = %.4f rad\n', abs(z), angle(z));
printf('z * conj(z) = %g\n', real(z * conj(z)));
printf('sqrt(-4) = %s\n', num2str(sqrt(-4)));

fs = 64;
n = 64;
t = timevec(n, fs);
x = cos(2 * pi * 8 * t + pi / 3);    % 8 Hz tone with a 60 degree phase
X = fft(x);
[peak, k] = max(abs(X(1:n/2)));
f = rfftfreq(n, fs);
printf('peak at %g Hz, phase %.1f degrees\n', f(k), angle(X(k)) * 180 / pi);

back = ifft(X);
printf('round trip ok: %d\n', max(abs(back - x)) < 1e-12);

subplot(2, 1, 1);
plot(f, abs(X(1:length(f))), 'b');
title('Magnitude');
ylabel('|X|');
subplot(2, 1, 2);
plot(f, angle(X(1:length(f))) * 180 / pi, 'r');
title('Phase');
xlabel('frequency (Hz)');
ylabel('degrees');
print('fft_complex.svg');

% Plotting a complex vector draws imag against real: the unit circle
theta = linspace(0, 2 * pi, 100);
figure
plot(exp(1i * theta), 'k');
title('exp(i*theta)');
print('fft_unit_circle.svg');
disp('wrote fft_complex.svg and fft_unit_circle.svg')
