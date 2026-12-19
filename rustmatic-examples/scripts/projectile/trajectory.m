function [t, x, y] = trajectory(v0, angle, g, n)
  theta = deg2rad(angle);
  flight = 2 * v0 * sin(theta) / g;
  t = linspace(0, flight, n);
  x = v0 * cos(theta) * t;
  y = v0 * sin(theta) * t - 0.5 * g * t .^ 2;
  y(end) = 0;
end
