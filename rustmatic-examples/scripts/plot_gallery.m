% A gallery of plot types, saved as one SVG with a 2x3 grid of panels.
x = linspace(0.1, 10, 60);
data = [2 3 3 4 4 4 5 5 6 7 1 2 3 4 4 5];
[xg, yg] = meshgrid(linspace(-2, 2, 25));
z = exp(-(xg.^2 + yg.^2)) .* cos(2 * xg);

subplot(2, 3, 1);
semilogy(x, exp(x / 2), 'b-', x, x.^2, 'r--', 'LineWidth', 1.5);
title('semilogy');
legend('exp(x/2)', 'x^2', 'Location', 'northwest');

subplot(2, 3, 2);
bar([1 2 3; 2 3 1; 3 1 2], 'stacked');
title('stacked bar');
xticks(1:3);
xticklabels({'A', 'B', 'C'});

subplot(2, 3, 3);
[counts, centers] = hist(data, 6);
hist(data, 6);
title('histogram');

subplot(2, 3, 4);
contourf(xg, yg, z, 8);
colormap(viridis(64));
colorbar;
title('contourf');

subplot(2, 3, 5);
surf(xg, yg, z);
view(-35, 30);
title('surf');

subplot(2, 3, 6);
t = 0:0.25:2*pi;
errorbar(t, sin(t), 0.1 + 0.05 * cos(t), 'ko');
hold on;
stairs(t, cos(t));
axis([0 7 -1.5 1.5]);
grid on;
title('errorbar + stairs');

sgtitle('rustmatic plot gallery');
print('plot_gallery.svg');
printf('tallest histogram bin: %d values near %.2f\n', max(counts), centers(counts == max(counts)));
printf('surface peak: %.3f\n', max(z(:)));
