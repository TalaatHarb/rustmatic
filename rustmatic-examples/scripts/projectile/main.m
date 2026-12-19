% Projectile motion: functions, loops, and plotting across files
v0 = 20; angle = 45; g = 9.81;
[t, x, y] = trajectory(v0, angle, g, 50);
printf('flight time: %.3f s\n', t(end));
printf('range: %.3f m\n', x(end));
printf('max height: %.3f m\n', max(y));
plot(x, y, 'g');
title('Projectile trajectory');
xlabel('distance (m)');
ylabel('height (m)');
grid on
print('projectile.svg');
