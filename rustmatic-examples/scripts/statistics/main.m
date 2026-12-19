% Multi-file project: main script plus function files in the same directory
data = [4 8 15 16 23 42];
[m, s] = mean_std(data);
printf('mean = %.3f, std = %.3f\n', m, s);
printf('normalized: ');
printf('%.2f ', normalize(data));
printf('\n');
