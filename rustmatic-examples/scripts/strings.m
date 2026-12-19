% String handling (interpreter only: the transpiler does not support string variables)
msg = sprintf('%d squared is %d', 7, 49);
disp(msg)
name = 'rustmatic';
disp(upper(name))
disp(['Hello, ' name '!'])
disp(strrep(name, 'matic', 'ic'))
printf('%s has %d characters\n', name, length(name));
if strcmp(name, 'rustmatic'), disp('names match'), end
color = 'green';
switch color
  case {'red', 'orange'}
    disp('warm')
  case 'green'
    disp('natural')
  otherwise
    disp('unknown')
end
try
  error('custom failure: %d', 42);
catch err
  disp(err.message)
end
disp(num2str(pi, 8))
