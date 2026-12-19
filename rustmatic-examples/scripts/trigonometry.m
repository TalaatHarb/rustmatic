% Trigonometry
angles = [0 30 45 60 90];
for a = angles
  printf('%3d deg: sin=%.4f cos=%.4f\n', a, sind(a), cosd(a));
end
r = pi / 6;
printf('sin^2 + cos^2 = %g\n', sin(r)^2 + cos(r)^2);
printf('atan2(1,1) = %.4f (pi/4 = %.4f)\n', atan2(1, 1), pi / 4);
x = linspace(0, pi, 5);
disp(sin(x))
