% Plotting: figures are written as SVG files
x = linspace(0, 2 * pi, 100);
plot(x, sin(x), 'b');
hold on
plot(x, cos(x), 'r');
title('Sine and cosine');
xlabel('x (radians)');
ylabel('amplitude');
legend('sin', 'cos');
grid on
print('sine_cosine.svg');
disp('wrote sine_cosine.svg')
