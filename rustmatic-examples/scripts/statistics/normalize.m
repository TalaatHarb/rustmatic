function y = normalize(x)
  [m, s] = mean_std(x);
  y = (x - m) / s;
end
