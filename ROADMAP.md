# Roadmap: Octave built-in functionality

Legend: [x] implemented, [ ] planned. Checked items describe the supported subset, not full Octave compatibility. Optimizations are deliberately deferred.

## Language / introspection
- [x] `type` (variables, built-ins, user functions; command and function form)
- [x] `exist` for variables, user functions and built-ins; `isvarname`; `who`/`whos`
- [ ] `exist` for files, `which`, `isa`, `class`
- [ ] `func2str`, `str2func`, function handles (`@`), `feval`, anonymous functions
- [x] `nargin` and `nargout` inside interpreter user functions
- [ ] `nargin`/`nargout` checks (`nargchk`, `narginchk`), `inputname`, `isargout`
- [x] `isequal` for two numeric matrices (string values are compared as numeric character codes)
- [ ] `eval`, `evalc`, `assert`, full type-aware `isequal` for strings

## Types
- [ ] logical type, integer types (`int8`..`uint64`), `single`
- [x] complex numbers (`real`, `imag`, `conj`, `angle`, `isreal`)
- [ ] cell arrays (`cell`, `cellfun`, `num2cell`, `cell2mat`), structs (`struct`, `fieldnames`, `isfield`)
- [ ] N-d arrays (`cat`, `permute`, `squeeze`)

## Elementwise math
- [x] trig/hyperbolic, `exp log log2 log10 sqrt abs floor ceil round fix sign gamma factorial`
- [x] `cbrt expm1 log1p exp2 nthroot isfinite primes`
- [ ] `erf erfc erfinv`, `lgamma`, `beta`, `realsqrt`, `factor`

## Construction and manipulation
- [x] `zeros ones eye rand randn randi linspace magic repmat reshape diag triu tril kron circshift colon`
- [x] `fliplr`, `flipud`, `flip`, `horzcat`, `vertcat` for numeric matrices
- [ ] `logspace`, `meshgrid`, `ndgrid`, `rot90`, `cat`, `vander`, `hilb`, `toeplitz`, `accumarray`
- [ ] `unique`, `union`, `intersect`, `setdiff`, `ismember`, `sortrows`

## Reductions and statistics
- [x] `sum prod mean median std var min max any all cumsum cumprod cummax cummin diff trapz sumsq range`
- [ ] `mode`, `histc`, `cov`, `corr`, `prctile`, `quantile`, `cumtrapz`, `dot` with dims

## Linear algebra
- [x] `det inv trace norm dot cross`, `\` and `/`
- [x] `rank`, `lu`, `qr`, `chol`, `eig`, `svd`, `pinv`, `expm`, `null`, `orth`, `cond`

## Signal processing
- [x] `fft`, `ifft`, `fftfreq`, `rfftfreq`, `timevec`, `fftshift`, `ifftshift`, `nextpow2`

## Strings
- [x] `num2str int2str mat2str sprintf str2double strcmp strcmpi strcat strrep strtrim upper lower blanks`
- [ ] `strsplit`, `strjoin`, `strfind`, `regexp`, `regexprep`, `substr`, `fliplr` on strings, `index`, `strncmp`, `isspace`, `isdigit`, `dec2bin`, `bin2dec`

## I/O and system
- [x] `disp printf fprintf puts input error warning tic toc time`
- [ ] `fopen`, `fgetl`, `fread`, `fwrite`, `save`, `load`, `exist` for files, `datestr`, `clock`, `cputime`, `getenv`

## Plotting
- [x] `plot scatter bar title xlabel ylabel legend grid hold print` (SVG)
- [x] `subplot`, `xlim/ylim`
- [ ] `hist`, `semilogx/y`, `loglog`, `errorbar`, `axis`, `surf`/`contour`

## Polynomials, interpolation and numerics
- [ ] `polyfit polyval roots conv deconv`, `interp1`, `cumtrapz`, `fzero`, `quad`, `ode45`
