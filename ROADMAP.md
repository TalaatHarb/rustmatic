# Roadmap: Octave built-in functionality

Legend: [x] done, [ ] planned. Optimizations are deliberately deferred.

## Language / introspection
- [x] `type` (variables, built-ins, user functions; command and function form)
- [ ] `exist`, `isvarname`, `which`, `who`/`whos`, `isa`, `class`
- [ ] `func2str`, `str2func`, function handles (`@`), `feval`, anonymous functions
- [ ] `nargin`/`nargout` checks (`nargchk`, `narginchk`), `inputname`, `isargout`
- [ ] `eval`, `evalc`, `assert`, `isequal` for strings

## Types
- [ ] logical type, integer types (`int8`..`uint64`), `single`
- [ ] complex numbers (`real`, `imag`, `conj`, `angle`, `isreal`)
- [ ] cell arrays (`cell`, `cellfun`, `num2cell`, `cell2mat`), structs (`struct`, `fieldnames`, `isfield`)
- [ ] N-d arrays (`cat`, `permute`, `squeeze`)

## Elementwise math
- [x] trig/hyperbolic, `exp log log2 log10 sqrt abs floor ceil round fix sign gamma factorial`
- [x] `cbrt expm1 log1p exp2 nthroot isfinite`
- [ ] `erf erfc erfinv`, `lgamma`, `beta`, `realsqrt`, `primes`/`factor`, `cummax`-style helpers for dims

## Construction and manipulation
- [x] `zeros ones eye rand randn randi linspace magic repmat reshape diag triu tril kron circshift`
- [ ] `logspace`, `meshgrid`, `ndgrid`, `rot90`, `colon`, `cat`, `vander`, `hilb`, `toeplitz`, `accumarray`
- [ ] `unique`, `union`, `intersect`, `setdiff`, `ismember`, `fliplr/flipud` (done), `sortrows`, `cummax/cummin` (done)

## Reductions and statistics
- [x] `sum prod mean median std var min max any all cumsum cumprod diff trapz sumsq range`
- [ ] `mode`, `histc`, `cov`, `corr`, `prctile`, `quantile`, `cumtrapz`, `dot` with dims

## Linear algebra
- [x] `det inv trace norm dot cross`, `\` and `/`
- [ ] `rank`, `lu`, `qr`, `chol`, `eig`, `svd`, `pinv`, `expm`, `null`, `orth`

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
