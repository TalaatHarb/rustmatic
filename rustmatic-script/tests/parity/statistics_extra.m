%%%% case statistics_extra_isargout
function [a, b, c] = probe()
  disp([isargout(1), isargout(2), isargout(3)]);
  a = isargout(1);
  b = isargout(2);
  c = isargout(3);
end
probe();
[~, b, c] = probe();
disp([b c]);
h = @probe;
[a, ~, c] = h();
disp([a c]);
try
  probe_invalid();
catch
  disp('invalid index');
end
function a = probe_invalid()
  a = isargout([1 0]);
end

%%%% case statistics_extra_tests
function c = myuniform_cdf(x)
  c = x;
end
printf("%.8f\n", t_test_2([1 2 3 4 5], [2 4 6 8 10], '<'));
[p, ks] = kolmogorov_smirnov_test([0.1 0.4 0.5 0.9], 'myuniform');
printf("%.8f %.8f\n", p, ks);
manova([-1 -1; -1 1; 1 -1; 1 1; 1 -1; 1 1; 3 -1; 3 1], [1;1;1;1;2;2;2;2]);
