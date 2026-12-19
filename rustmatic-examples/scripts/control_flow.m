% Conditionals and loops
for i = 1:15
  if mod(i, 15) == 0
    disp('FizzBuzz')
  elseif mod(i, 3) == 0
    disp('Fizz')
  elseif mod(i, 5) == 0
    disp('Buzz')
  else
    disp(i)
  end
end

total = 0;
k = 1;
while k <= 100
  total += k;
  k++;
end
printf('sum 1..100 = %d\n', total);

n = 27; steps = 0;
do
  if mod(n, 2) == 0, n = n / 2; else n = 3 * n + 1; end
  steps++;
until n == 1
printf('collatz(27) takes %d steps\n', steps);

day = 3;
switch day
  case {1, 7}
    disp('weekend')
  case 3
    disp('midweek')
  otherwise
    disp('weekday')
end
