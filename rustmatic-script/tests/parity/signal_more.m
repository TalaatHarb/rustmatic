% String, complex and error forms of the signal functions.
%%%% case signal_more_1
z = fft2([1 2 3; 4 5 7], 2, 4);
printf('%.6f %.6f\n', [real(z(:)) imag(z(:))]');
disp(isreal(ifft2(fft2([1 2 3; 4 5 7]))));
try, fft2([1 2], -1, 2), catch e, disp(e.message), end
try, fft2([1 2], 2, NaN), catch e, disp(e.message), end
try, fftn([1 2], 3), catch e, disp(e.message), end
%%%% case signal_more_2
z = fftconv([1 2i 3], [1; 1i]);
printf('%.6f %.6f\n', [real(z) imag(z)]');
z = fftfilt([1 1i], [1 2 3i]);
printf('%.6f %.6f\n', [real(z); imag(z)]);
printf('%d ', filter2([1 2; 3 4], magic(3), 'full')); disp('');
printf('%d ', filter2([1 2; 3 4], magic(3), 'valid')); disp('');
printf('%d ', size(filter2(ones(4), magic(3), 'valid'))); disp('');
try, filter2(1, 2, 'foo'), catch e, disp(e.message), end
try, fftconv(ones(2), 1), catch e, disp(e.message), end
try, fftfilt(ones(2), 1), catch e, disp(e.message), end
%%%% case signal_more_3
[h, w] = freqz([1 2 3], [1 .5], 4, 'whole');
printf('%.6f %.6f %.6f\n', [real(h) imag(h) w]');
[h, w] = freqz([1 2i], 1, 3, 'whole', 100);
printf('%.6f %.6f %.6f\n', [real(h) imag(h) w]');
[h, w] = freqz([1 2i], 1, 3);
printf('%.6f ', w); disp('');
try, h = freqz(ones(2)), catch e, disp(e.message), end
%%%% case signal_more_4
[y, sf] = filter([1 1i], 1, [1 2 3], .5);
printf('%.6f %.6f\n', [real([y sf]); imag([y sf])]);
try, filter([1 2], 1, [1 2 3], [1 2 3]), catch e, disp(e.message), end
try, filter([1 2], 1, magic(3), [1 2]), catch e, disp(e.message), end
try, filter([1 2], 1, [1 2 3], [], 3), catch e, disp(e.message), end
%%%% case signal_more_5
printf('%.6f ', detrend([1 2 6], 'constant')); disp('');
printf('%.6f ', detrend([1 2 6 3], 'Linear')); disp('');
try, detrend([1 2 3], 'cubic'), catch e, disp(e.message), end
try, detrend('abc'), catch e, disp(e.message), end
printf('%.6f ', hamming(4, 'periodic')); disp('');
printf('%.6f ', hanning(4, 'periodic')); disp('');
printf('%.6f ', abs(blackman(4, 'periodic'))); disp('');
printf('%.6f ', hanning(3, 'symmetric')); disp('');
try, hamming(4, 'foo'), catch e, disp(e.message), end
try, hanning(-1), catch e, disp(e.message), end
%%%% case signal_more_6
[p, w] = periodogram([1 2 -1 3], [], 6, 'twosided');
printf('%.6f %.6f\n', [p w]');
[p, w] = periodogram([1 2i -1 3], [], 6, 10, 'onesided');
printf('%.6f %.6f\n', [p w]');
try, p = periodogram(1:4, 1:3); catch e, disp(e.message), end
%%%% case signal_more_7
s = sin((1:80)');
[y, c] = stft(s, 16, 8, 8, 'hamming');
printf('%d ', size(y), c); disp('');
r = synthesis(y, c);
printf('%d %.6f\n', numel(r), max(abs(r - s(5:5 + numel(r) - 1))));
y = stft(s, 40, 8, 8, 'rectangle');
printf('%.6f ', y(:, 2)); disp('');
try, stft(s, 16, 8, 8, 'foo'); catch e, disp(e.message), end
try, synthesis(ones(4), [1 2]); catch e, disp(e.message), end
%%%% case signal_more_8
printf('%.6f %.6f\n', spectral_adf([3 1 .5 -.2 .1], 'rectangle', .3)');
printf('%.6f %.6f\n', spectral_adf([3 1 .5 -.2 .1], 'triangle', .3)');
printf('%.6f %.6f\n', spectral_xdf([4 2 1 .5 3 7], 'rectangle', .3)');
printf('%.6f %.6f\n', spectral_xdf([4 2 1 .5 3 7], 'triangle', .3)');
try, spectral_adf([3 1], 2); catch e, disp(e.message), end
%%%% case signal_more_9
try, sinetone([1 2], 8000, 1, [1 2 3]); catch e, disp(e.message), end
try, fractdiff([1 2 3], -2); catch e, disp(e.message), end
try, durbinlevinson([5 2 1], [.4 .1], 4); catch e, disp(e.message), end
try, autoreg_matrix(ones(2), 1); catch e, disp(e.message), end
try, hurst(3); catch e, disp(e.message), end
try, arch_fit(ones(2), 1, 1); catch e, disp(e.message), end
try, arma_rnd(ones(2), 1, 1, 3); catch e, disp(e.message), end
