# Roadmap: Octave built-in functionality

Legend: [x] implemented, [ ] planned. Checked items describe the supported subset, not full Octave compatibility. Optimizations are deliberately deferred.

The transpiler has a standalone numeric backend and a dynamic backend using the
interpreter runtime. Features noted below as using the dynamic backend are not
interpreter-only. Known behavioral differences are tracked in
[TRANSPILER_GAPS.md](TRANSPILER_GAPS.md); parity is a goal, not a guarantee.
The numeric backend falls back for potentially undefined variables and names
that may collide in generated Rust.

Open items carry an effort size: **S** is contained in one module and follows existing patterns,
**M** needs a new algorithm or touches several modules, and **L** changes the value model or adds a
subsystem across the core, interpreter, transpiler and web build. What each one involves is listed in
[Remaining work](#remaining-work-effort-and-what-is-involved).

## Remaining work: effort and what is involved

| Task | Effort | What is involved |
|---|---|---|
| Shape of empty text: every empty string is 0x0, so results Octave makes 1x0 (`'abc'(1:0)`, `sprintf('')`, `repmat('a',1,0)`, `strcat('','')`) differ in `size` only | M | `Value::Str` holds only the text; needs a shape on strings, touching about 300 uses, and is best done together with multi-row char arrays |
| Wrong results in existing functions: `std`/`var` ignore `opt`, `lu` picks the last row on pivot ties, `givens(0, y)` has the wrong sign for `y < 0`, `full` rejects complex input | S | Local fixes in `reduce`, `decomp::lu_factor` (also the same pivot search in `linalg.rs` and `matfun_extra.rs`), `matfun_extra::givens` and the complex dispatch, each with an Octave case |
| One-sided test alternatives | S | `stat_tests.rs` already parses alternatives; pass the string from the interpreter. Octave 8.4 core lacks these functions, so check against the statistics package or published values |
| `kolmogorov_smirnov_test`, `manova` | S | Look up the `*cdf` by name; Wilks' lambda from existing eigenvalue and distribution code. Not in Octave 8.4 core |
| Random `gallery` families (`randsvd`, `qmult`, `randcorr`, ...) | S | Random orthogonal factors; only checkable through properties (singular values, orthogonality) |
| `arch_rnd`, `diffpara` | S | Formulas are short, but Octave 8.4 returns the wrong length for `arch_rnd` and fails for `diffpara`, so results need another reference |
| Complex `toeplitz`/`hankel`, diagonal-conflict warnings, complex matrix predicates, complex set operations | S | Complex variants beside the real ones; ordering by modulus then argument for sets |
| `isargout` | S | Record ignored (`~`) outputs in the call frame, in the interpreter and dynamic backend |
| `cov` NaN-row options, complex statistics, `meansq`/`quantile` corner cases | S | Option parsing plus complex paths; some tests pin current behavior and must change |
| `spy`, `gplot`, `treeplot`, `etreeplot`, `triplot`, `qqplot`, `ppplot`, `freqz_plot`, `odeplot` | S-M | Existing SVG line and marker primitives; `treelayout` is done. Needs visual checks, not Octave value comparison |
| Generalized `eigs`, `ichol`/`ilu` options, `spparms` | M | Generalized eigenproblem reduction, thresholded factorizations, option structs |
| Ordered `schur`, `ordschur`, `qz`, generalized `balance` | M | Swapping 1x1/2x2 diagonal blocks and the QZ iteration (`qzhess` is done); compare invariants because vectors are not unique |
| Complex input for `cholinsert`, `choldelete`, `cholshift`, `qrupdate`, `qrshift`, `luupdate`, `krylov`, `qzhess` | M | Complex Givens rotations and `CMatrix` versions of the update kernels in `linalg_more.rs` |
| Complex `sqrtm`/`logm` | M | Work on the complex Schur form (now available from `schur(A, "complex")`) |
| Complex Bessel/Airy arguments | M | Series, asymptotic and recurrence regions in the complex plane, with accuracy checks near their boundaries |
| `splinefit` `"robust"`, `"beta"`, `"constraints"` | M | Reweighted and equality-constrained least squares |
| Complex polynomial operations | M | Complex paths for `polyval`, `polyfit`, `conv`, `residue` and friends |
| Nested function handles to subfunctions | M | Capture scope in handles and in the generated Rust |
| `lsode`, stiff solvers, `daspk`/`dassl`/`dasrt` | M-L | Variable-order BDF with Newton iterations and Jacobians, consistent initial conditions, root finding, option functions |
| `Events`, `OutputFcn`, `Display`, solution structs | M | Callbacks inside the ODE and optimizer loops, event root finding |
| `textscan` formats, local time zones, `system`/`popen` | M | Format parser extensions; time-zone data and processes are unavailable in WASM and need fallbacks |
| MAT v4, sparse MAT arrays | M | Additional binary readers and writers |
| MAT v7.3 | L | HDF5 support that also builds for `wasm32-wasip1` |
| N-D arrays (`cat`, `permute`, N-D `fftn`, `interp3`, `interpn`, 3-D `curl`/`divergence`, `vec` with `dim` > 2, N-D cells and structs) | L | Replace `Array2` in `Matrix` and `Value`; revisit indexing, broadcasting, reductions, display, MAT I/O and both transpiler backends |
| True logical, integer and `single` types, `typecast`, typed bit operations | L | Type tags on every value, result-type rules for each operator, typed masks, display and I/O |
| Multi-row character matrices | L | Character matrix value type; every string function returning a cell column today changes |
| Type-aware `isequal` | M | Class comparison; complete only after the type work above |
| True sparse storage, `sparse_auto_mutate` | L | CSC value type, sparse kernels and fill-reducing factorizations, display, `issparse` semantics |
| `containers.Map`, `inputParser`, `string` objects | L | Handle semantics, method calls and `obj(key)` indexing in the parser, interpreter and transpiler |
| classdef | L | New syntax, object model, properties, methods, inheritance |
| 3-D and N-D geometry (`voronoin`, `griddata3`, `griddatan`, `trimesh`, `trisurf`, `tetramesh`) | L | N-D hull with exact predicates, then triangulation, interpolation and 3-D rendering |
| Raster/PDF output | M | SVG rasterizer or PDF writer that also builds for WASM |
| Graphics handles (`set`/`get`), interactive windows | L | Persistent graphics object tree replacing the current figure model; a GUI backend |
| `fftw` planner | S | Accept and ignore planner options; no numerical effect |

## Language / introspection
- [x] `type` (variables, built-ins, user functions; command and function form)
- [x] `exist` for variables, user functions and built-ins; `isvarname`; `who`/`whos`
- [x] `class` (`double`, `char`, `function_handle`) and `isa` (including `numeric`/`float`)
- [x] `exist` for files and folders (2/7) and for `name.m` functions found lazily in the current directory or on the `addpath` search path
- [x] `which` (command and function form; built-ins have no source path), `nargchk`, `vectorize`; dynamic backend
- [x] Function handles (`@name`) and anonymous functions (`@(x) ...`) with value capture, Octave-style display, `feval`, `func2str`, `str2func`, `is_function_handle`; transpiled through the dynamic backend
- [x] `arrayfun` with uniform outputs (multiple outputs supported), `bsxfun`, and operator functions (`plus`, `minus`, `times`, `mtimes`, `power`, `eq`, `and`, `not`, `transpose`, ...)
- [x] `cellfun` (handles or function names such as `'isempty'`)/`structfun` and `arrayfun` with `'UniformOutput', false` (cell results) and `'ErrorHandler'`; dynamic backend
- [ ] **(M)** Nested function handles to subfunctions
- [x] `nargin` and `nargout` inside interpreter user functions; `varargin`/`varargout` in user functions and `varargin` in anonymous functions
- [x] Argument checks `narginchk`, `nargoutchk`, `print_usage`, `inputname`, `nthargout`, `validateattributes`, `assert` (condition, message and tolerance forms)
- [ ] **(S)** `isargout`
- [x] `isequal` for numeric matrices and for cell arrays and structs (compared recursively, struct field order ignored; string values are compared as numeric character codes)
- [x] `eval` (including the `eval(try, catch)` form and returned values), `evalc`, `evalin`, `assignin`, `keyboard` (prints a message, no debugger); dynamic backend
- [x] Error handling: `error(id, fmt, ...)` and `error(struct)`, `catch ME` binds a struct with `message`, `identifier` and `stack`, `MException`, `throw`, `rethrow`, `lasterr`, `lasterror`, `getReport`; there is no class system, so `class(ME)` is `'struct'`
- [ ] **(M-L)** Full type-aware `isequal` for strings, `containers.Map`, `inputParser`, `string` objects, classdef

## Types
- [x] Integer-type conversions emulated on doubles: `int8`..`uint64` round half away from zero and saturate (NaN becomes 0), `single` rounds to the nearest `f32`, `intmax`/`intmin`, `cast`, `idivide`, class-name arguments such as `zeros(2, 'int32')`; results stay doubles (`class(int8(3))` is `'double'`, `isinteger` is 0, `isfloat` is 1)
- [ ] **(L)** True logical type, integer types (`int8`..`uint64`) and `single` with integer arithmetic semantics, `typecast`
- [x] complex numbers (`real`, `imag`, `conj`, `angle`, `isreal`)
- [x] Additive core N-D real array storage, reshape and elementwise broadcasting (`DenseArray`); script integration remains planned
- [x] 2-D cell arrays and struct arrays: `{}` literals, `c{i}`/`c(i)` indexing, comma-separated lists (`c{:}`, `[s.f]`), nested and growing assignment (`s.a.b = 1`, `s(2).x = 3`, `c{end+1} = v`), dynamic fields `s.(name)`, deletion, Octave-style display, `for` over cells, cell `case` labels, and the builtins `cell`, `iscell`, `iscellstr`, `isstruct`, `struct`, `fieldnames`, `numfields`, `isfield`, `rmfield`, `setfield`, `getfield`, `orderfields`, `struct2cell`, `cell2struct`, `num2cell`, `cell2mat`, `deal`; transpiled through the dynamic backend
- [x] `mat2cell` and `cellslices` (dynamic backend)
- [ ] **(L)** N-D cell and struct arrays
- [ ] **(L)** N-d arrays (`cat`, `permute`, `squeeze`)

## Elementwise math
- [x] trig/hyperbolic, `exp log log2 log10 sqrt abs floor ceil round fix sign gamma factorial`
- [x] `cbrt expm1 log1p exp2 nthroot isfinite primes`
- [x] `reallog`, `realsqrt` for real matrices
- [x] Real `sech`, `csch`, `coth`, `acot`, `atand`, `acotd`, `atan2d`, `secd`, `cscd`, `cotd`
- [x] Real `erf`, `erfc`, `erfcx`, `erfi`, `erfinv`, `erfcinv`, `dawson`, `expint`, `gammaln`/`lgamma`, `gammainc`, `beta`, `betaln`, `betainc`, `betaincinv` (`'lower'`/`'upper'` tails), `bincoeff`, `psi`, `ellipke`, `ellipj`, `legendre` (`unnorm`/`sch`/`norm`)
- [x] `asind`, `acosd`, `asecd`, `acscd`, `asec`, `acsc`, `asech`, `acsch`, `acoth`, `signbit`, `pow2`, `realpow`, `chop`, `flintmax`, `perms`, `rat` (string and `[n, d]` forms), `rats`; exact `tand` at odd multiples of 90 degrees
- [x] Bit operations on non-negative integer doubles: `bitand`, `bitor`, `bitxor`, `bitshift`, `bitcmp`, `bitget`, `bitset`
- [x] Real-order Bessel functions `besselj`, `bessely`, `besseli`, `besselk` (optional scaling flag and `ierr` output) and `airy` (k = 0..3) for real arguments; results that would be complex raise an error
- [x] `besselh` (Hankel functions, complex results; dynamic backend)
- [x] All `gammainc` tails (`lower`, `upper`, `scaledlower`, `scaledupper`) and `expint` for negative and complex arguments
- [x] `list_primes`, `roundb`, `cplxpair`, 2-D `divergence` and `curl`
- [ ] **(M)** Complex Bessel/Airy values for real-only functions; **(L)** integer-typed bit operations
- [x] `wrapTo180`, `wrapToPi`, `wrapTo360`, `wrapTo2Pi`, `sub2ind`, `ind2sub`, `factor`
- [x] `cart2pol`, `pol2cart`, `cart2sph`, `sph2cart` for real 2-D numeric inputs

## Construction and manipulation
- [x] `zeros ones eye rand randn randi linspace magic repmat reshape diag triu tril kron circshift colon`
- [x] `fliplr`, `flipud`, `flip`, `horzcat`, `vertcat` for numeric matrices
- [x] `rot90`, `vander`, `hilb`, `toeplitz`, `hankel` for real 2-D matrices
- [x] `isdiag`, `istril`, `istriu`, `isbanded`, and one-argument `bandwidth` for real matrices
- [x] `logspace` (finite, infinite and complex limits); `triu`/`tril` with a diagonal offset; real `meshgrid` and `ndgrid` for up to two coordinates
- [x] 2-D `cat`, `permute`, `ipermute`, `squeeze`, `shiftdim`, `rotdim`, `nonzeros`, `common_size`, `repelems`, `lookup` (with `m`/`b`/`l`/`r` options), `issorted` (modes and `'rows'`), `nth_element`, `randperm`, `rande`
- [x] `accumarray` with 1-D/2-D subscripts, size, fill value and a function-handle reducer
- [x] `gradient` and `del2` with optional spacings
- [x] `accumdim`, `randp`, `randg`, `commutation_matrix`, `duplication_matrix`, `gallery` (46 deterministic families; dynamic backend)
- [ ] **(L)** N-D grids, N-D `cat`/`accumarray`; **(S)** complex `toeplitz` and `hankel`, diagonal-conflict warnings, random `gallery` families
- [x] `issymmetric`, `ishermitian`, `isdefinite` (tolerances, skew option, complex), `bandwidth` string options
- [ ] **(S)** Complex `isdiag`, `istril`, `istriu` and `isbanded`
- [x] Set operations following Octave 9: `unique` (`[u, i, j]`, `'rows'`, `'first'`, `'last'`, `'stable'`, `'sorted'`, `'legacy'`), `union`, `intersect`, `setdiff`, `setxor` (index outputs and options), `ismember` (`[tf, loc]`, `'rows'`), on numeric data, character sets and cell arrays of strings (also mixed); NaNs are distinct; `powerset`, `uniquetol` (`ByRows`, `DataScale`, `OutputAllIndices`). Options, char/cellstr forms, `powerset` and `uniquetol` use the dynamic backend
- [x] `sort` with `dim` and `'descend'`, `find(x, n[, 'last'])` and `[r, c, v] = find(x)`, `diff(x, n, dim)`, `fliplr`/`flipud`/`flip` on strings
- [x] Real 2-D `sortrows` (including signed column selectors and row indices), `vec`, `vech`, and `blkdiag`
- [x] Real 2-D `resize`, `shift`, `prepad`, and `postpad` with numeric padding and dimensions
- [x] `vec` with dimension 1 or 2
- [ ] **(S)** Complex set operations

## Reductions and statistics
- [x] `sum prod mean median std var min max any all cumsum cumprod cummax cummin diff trapz sumsq range`
- [x] Real 2-D `cumtrapz`, `cov` (Octave 9.1+ two-input behavior), and `corr`
- [x] Real 2-D `mode` and `histc` (up to two outputs), and numeric-dimension `meansq`
- [x] Real 2-D `quantile` and `prctile`, default interpolation method, numeric dimensions 1 and 2
- [x] Real 2-D `skewness`, `kurtosis`, `moment` (types `c`/`a`/`r` and combinations), `iqr`, `statistics`
- [x] Moving-window statistics `movmean`, `movsum`, `movmedian`, `movmax`, `movmin`, `movstd`, `movvar`, `movprod` (`Endpoints` `shrink`/`discard`/`fill`/numeric, `omitnan`), `normalize`, `rescale`, `histcounts` (bin counts, edges and normalizations); `'all'` for `sum`, `prod`, `max`, `min`, `mean` and similar reductions
- [x] `rng` (seed, `'default'`, `'shuffle'`, saved state struct) and legacy `rand`/`randn`/`randi` with `'seed'`, `'state'` or `'twister'`; dynamic backend
- [x] `quantile` methods 1-9, third `mode` output (dynamic backend), `dot` of matrices with `dim`
- [ ] **(S)** `std`/`var` normalization option, complex statistics and `cov` NaN-row options
- [x] Probability distributions: `*pdf`, `*cdf`, `*inv` and `*rnd` families (beta, binomial, Cauchy, chi-square, discrete, empirical, exponential, F, gamma, geometric, hypergeometric, Laplace, logistic, lognormal, negative binomial, normal, Poisson, standard normal, t, discrete and continuous uniform, Weibull), `kolmogorov_smirnov_cdf`, `wienrnd`; scalar expansion of parameters, NaN for invalid parameters, draws use the shared deterministic `rand` generator
- [x] Basic statistics `center`, `zscore`, `ranks`, `run_count`, `runlength`, `spearman`, `kendall`, `probit`, `logit`, `cloglog`, `table`, `bounds`, `mad`, `nchoosek` (including k-combinations of a vector)
- [x] Hypothesis tests (`anova`, `bartlett_test`, `chisquare_test_*`, `cor_test`, `f_test_regression`, `hotelling_test*`, `kolmogorov_smirnov_test_2`, `kruskal_wallis_test`, `mcnemar_test`, `prop_test_2`, `run_test`, `sign_test`, `t_test*`, `u_test`, `var_test`, `welch_test`, `wilcoxon_test`, `z_test*`) and `logistic_regression`; script calls compute two-sided p-values only (no `alt` argument), and `cor_test` uses Pearson correlation
- [ ] **(S)** `kolmogorov_smirnov_test` (requires a distribution-name argument), `manova`, one-sided test alternatives; **(S-M)** `qqplot`, `ppplot`

## Sparse matrices (dense-backed)
- [x] Sparse API over dense storage: `sparse`, `full`, `spalloc`, `speye`, `spones`, `spdiags`, `sprand`, `sprandn`, `sprandsym`, `spconvert`, `nzmax`, `spstats`, `etree`, orderings (`amd`, `colamd`, `symamd`, `ccolamd`, `csymamd`, `colperm`, `symrcm`, `dmperm`), `sprank`, `symbfact`, `spaugment`, `normest`, `normest1`, `condest`, `eigs`, `svds`, iterative solvers (`pcg`, `pcr`, `gmres`, `bicg`, `bicgstab`, `cgs`, `qmr`, `tfqmr`) and incomplete factorizations (`ichol`, `ilu` with ILU(0))
- [x] Interpreter: `pcg`, `pcr`, `gmres`, `bicgstab`, `cgs`, `tfqmr` accept function handles for the operator and preconditioners
- [x] `spfun` (dynamic backend; full result) and `treelayout`
- [ ] **(L)** True sparse storage (`issparse` always returns 0 and results are full matrices); **(M)** generalized `eigs`, `ichol`/`ilu` options, `spparms`; **(S-M)** sparse plots (`spy`, `gplot`, `treeplot`, `etreeplot`)

## Linear algebra
- [x] `det inv trace norm dot cross`, `\` and `/`
- [x] `rank`, `lu`, `qr`, `chol`, `eig`, `svd`, `pinv`, `expm`, `null`, `orth`, `cond`
- [x] Real 2-D `polyarea` and `rectint` for polygon areas and box intersections
- [x] Real `hess`, `schur` (quasi-triangular), `sqrtm`, `logm`, `sylvester`, `rcond`, `linsolve`, `rref`, `givens`, `planerot`, `mgorth`, `housh`, `balance`, `cholinv`, `chol2inv`, `subspace`, `condeig`
- [x] Special matrices `pascal`, `rosser`, `wilkinson`, `hadamard` (2^k, 12·2^k, 20·2^k, 28·2^k), `invhilb`
- [x] Factorization updates `cholupdate`, `cholinsert`, `choldelete`, `cholshift`, `qrupdate`, `qrinsert`, `qrdelete`, `qrshift`, `luupdate`
- [x] `krylov`, `qzhess`, `rsf2csf`, `matrix_type`, `svd_driver` (no effect on results), 2-D `blkmm`; `schur` (`"real"`/`"complex"`), `balance` and `linsolve` options
- [ ] **(M)** Complex `sqrtm`/`logm` results, ordered `schur`, `ordschur`, `qz`, generalized `balance`

## Signal processing
- [x] `fft`, `ifft`, `fftfreq`, `rfftfreq`, `timevec`, `fftshift`, `ifftshift`, `nextpow2`
- [x] Real 2-D `sinc`, `unwrap` and symmetric `bartlett`, `blackman`, `hamming`, `hanning` windows
- [x] `filter` with initial/final states and complex data, `detrend` of any order or `"constant"`/`"linear"`, periodic windows
- [x] 2-D `fft2`, `ifft2`, `fftn`, `ifftn`, `fftconv`, `fftfilt`, `filter2`, `freqz` outputs, `periodogram`, `stft`, `synthesis`, `spectral_adf`, `spectral_xdf`
- [x] `sinetone`, `sinewave`, `spencer`, `autoreg_matrix`, `durbinlevinson`, `yulewalker`, `fractdiff`, `hurst`, `arch_fit`, `arch_test`, `arma_rnd`
- [ ] **(S)** `arch_rnd`, `diffpara` (no usable Octave 8.4 reference), `fftw`; **(S-M)** `freqz_plot`; **(L)** N-D transforms

## Strings
- [x] `num2str int2str mat2str sprintf str2double strcmp strcmpi strcat strrep strtrim upper lower blanks`
- [x] Character-row `strfind` (including overlaps), `strncmp`, `strncmpi`, `startsWith`, `endsWith`, and ASCII character classification (`isspace`, `isdigit`, `isalpha`, `isletter`, `isalnum`, `islower`, `isupper`, `isxdigit`, `isascii`, `iscntrl`, `isgraph`, `isprint`, `ispunct`); dynamic backend
- [x] String splitting and joining (`strsplit` with `CollapseDelimiters`/`DelimiterType`, `ostrsplit`, `strjoin`, `strtok`), regular expressions (`regexp`/`regexpi` with all outputs, selectors and `'once'`, `regexprep`, `regexptranslate`), `substr`, `index`, `rindex`, base conversion (`dec2bin`, `dec2hex`, `dec2base`, `bin2dec`, `hex2dec`, `base2dec`), `deblank`, `strjust`, `validatestring`, `do_string_escapes`, `undo_string_escapes`, `strvcat`, `cellstr`; dynamic backend
- [x] Cell-array forms of `strcmp`, `strcmpi`, `strncmp`, `strncmpi`, `upper`, `lower`, `strtrim`, `strrep`, `char`, `regexp`, `regexprep`, `deblank`
- [x] `contains`, `newline`, `cstrcat`, `genvarname`, `fliplr`/`flipud`/`flip` on strings, `mat2str(x, n)`, `num2str` of matrices with Octave column layout; dynamic backend
- [ ] **(L)** Multi-row character matrices (multi-row results such as `dec2bin` of a vector, `strvcat` and `char` of several strings are returned as column cell arrays of strings), locale-aware character classification, `string` objects

## I/O and system
- [x] `disp printf fprintf puts input error warning tic toc time`
- [x] File handles: `fopen`, `fclose`, `fgetl`, `fgets`, `fskipl`, `feof`, `frewind`, `fseek`, `ftell`, `fflush`, `SEEK_SET`/`SEEK_CUR`/`SEEK_END`, `stdin`, `freport`, `fread`/`fwrite` (precisions, skip, sizes; `'*char'` returns a row string), `fprintf`/`fputs`/`fdisp` to files, `fscanf`, `sscanf`, `textscan` (basic `%f`/`%d`/`%s`), `textread`, `strread`, `fileread`, `importdata`
- [x] `save`/`load` in command and function syntax (`-ascii`, `-double`, `-tabs`, `-append`, `-struct`, wildcards, `S = load(...)`) using Octave text or MATLAB Level 5 (`-v6`, `-v7`) format; `dlmread`, `dlmwrite`, `csvread`, `csvwrite`
- [x] File system: `exist` for files/folders, `isfile`, `isfolder`, `isdir`, `is_absolute_filename`, `make_absolute_filename`, `dir`, `ls`, `glob`, `pwd`, `cd`, `mkdir`, `rmdir`, `delete`, `unlink`, `copyfile`, `movefile`, `rename`, `tempdir`, `tempname`, `fullfile`, `fileparts`, `filesep`, `pathsep`
- [x] Environment and system: `getenv`, `setenv`, `putenv`, `unsetenv` (interpreter-local), `computer`, `ispc`, `isunix`, `ismac`, `nproc`, `getpid`, `version`, `OCTAVE_VERSION`
- [x] Search path: `addpath`, `rmpath`, `path`, `genpath`, `run`, `source`; unknown names are resolved lazily from `name.m` in the current directory, then the path
- [x] Dates and times (UTC): `clock`, `cputime`, `date`, `now`, `datenum`, `datevec`, `datestr`, `weekday`, `etime`, `calendar`, `eomday`, `is_leap_year`, `addtodate`
- [ ] **(M)** MAT v4 and sparse MAT arrays, `textscan` format details beyond `%f`/`%d`/`%s`, local time zones, `system`/`popen`; **(L)** MAT v7.3/HDF5 `save`/`load`
- File, file-system, environment and date-text functions use the dynamic backend; numeric date functions (`datenum`, `datevec`, `weekday`, `clock`, `etime`, ...) can use the standalone backend

## Plotting
- [x] `plot scatter bar title xlabel ylabel legend grid hold print` (SVG)
- [x] `subplot`, `xlim/ylim`
- [x] Line family: `plot` (multiple series, line specs, `LineWidth`/`Color`/`LineStyle`/`Marker`/`MarkerSize`/`MarkerFaceColor`/`DisplayName`, complex data), `semilogx`, `semilogy`, `loglog`, `line`, `plot3`, `stairs`, `stem`, `area`, `fill`/`patch`, `errorbar`, `polar`, `quiver`, `scatter` (sizes and colours), `scatter3`, `fplot` (dynamic backend)
- [x] Bars and histograms: `bar`/`barh` (grouped, stacked, width), `hist` (`[nn, xx]` outputs), `histogram`, `pie`
- [x] Surfaces and images: `imagesc`, `image`, `pcolor`, `surf`, `mesh`, `contour`, `contourf` (marching squares), `colorbar`, `colormap` (`viridis parula jet gray hot cool spring summer autumn winter bone copper hsv`), `caxis`/`clim`, `shading`, `view`
- [x] Axes and annotation: `axis` variants, `xlim`/`ylim`/`zlim` (including queries), `xticks`/`yticks`/`zticks`, `xticklabels`/`yticklabels`, `title`, `xlabel`/`ylabel`/`zlabel`, `text`, `sgtitle`, `legend` options, `box`, `grid minor`, `hold`, `ishold`
- [x] Figures: `figure(n)`, `clf`, `cla`, `close`, `gcf`, `gca`, `subplot`, `newplot`, `drawnow`, `refresh`, `print`/`saveas` (SVG only)
- [ ] **(M)** Raster/PDF output; **(L)** graphics handle properties (`set`/`get`), interactive windows; **(S-M)** command syntax beyond `hold`/`grid`/`axis`/`close`, statistical and sparse plots (`qqplot`, `spy`, `triplot`, ...)
- Numeric plot calls can use the standalone backend; `fplot` and handle-based calls use the dynamic backend. See `rustmatic-examples/scripts/plot_gallery.m`

## Polynomials, interpolation and numerics
- [x] Real polynomial `polyval` (two arguments), `polyder` (one polynomial or a product), `polyint` (optional integration constant), `compan`, and full vector `conv`
- [x] Real polynomial `deconv`, `polyvalm`, `polyreduce`, and `polyaffine` (finite coefficients where required)
- [x] Real `conv` with literal `full`, `same`, and `valid` shapes; two-output `polyder` for constant denominators or nonzero constant numerators and linear denominators
- [x] One-output real `polyfit` with finite vectors and degree less than the sample count; three-input linear `interp1` with distinct finite sample points
- [x] `roots` (including complex roots via the dynamic backend), `poly`, `mpoles`, `polygcd`, `residue` (both directions), full `conv2` (including separable form) and 2-D `convn`, `padecoef`
- [x] Piecewise polynomials `mkpp`, `unmkpp`, `ppval`, `ppder`, `ppint` (pp structs use the dynamic backend), not-a-knot/complete `spline` and `pchip` (pp output with two arguments), `interp1(y, xi)` and `interp1(x, y, xi, extrapval)`, `interpft`
- [x] `interp1` method strings (`'nearest'`, `'previous'`, `'next'`, `'linear'`, `'pchip'`, `'cubic'`, `'spline'`) and `'extrap'` from scripts
- [x] `polyeig` (polynomial eigenvalue problems, complex eigenvalues, `[V, z]`; dynamic backend); `poly` of complex-conjugate roots returns a real polynomial
- [x] `interp2` methods (`nearest`, `linear`, `pchip`, `cubic`, `spline`) and extrapolation value; `conv2`/`convn` shapes and complex input
- [x] `splinefit` (order and periodic options), `ppjumps`, `polyout`; dynamic backend
- [ ] **(L)** `interp3`, `interpn`; **(M)** complex polynomial operations, `splinefit` `"robust"`/`"beta"`/`"constraints"`

## Computational geometry (2-D)
- [x] `convhull`, `convhulln`, `delaunay`, `delaunayn`, `voronoi`, `tsearch`, `tsearchn`, `dsearch`, `dsearchn`, `griddata` (`linear`/`nearest`), `inpolygon`, using exact adaptive predicates
- [ ] **(L)** 3-D and higher-dimensional point sets, `voronoin`, `griddata3`, `griddatan`, triangulation plots (`triplot`, `trimesh`, `trisurf`, `tetramesh`)

## Mathematical programming
- [x] `glpk` (simplex with branch and bound for integer variables; `param` ignored), `qp` (active set), `pqpnonneg`, `ols`, `gls`, `lscov`, `colloc`
- [x] `sqp` with function-handle objective and constraints (damped BFGS with an L1 merit function); dynamic backend

## Functionals (function-handle driven; dynamic backend)
- [x] `fzero` (Alefeld-Potra-Shi), `fminbnd` (Brent), `fminsearch` (Nelder-Mead), `fminunc` (BFGS), `fsolve` (Levenberg-Marquardt) with `[x, fval, exitflag, output]` (`output` struct with iteration and evaluation counts), and `lsqnonneg`
- [x] `quad`, `quadgk` (infinite limits, waypoints), `quadl`, `quadv`, `integral` (`AbsTol`/`RelTol`/`Waypoints`), `dblquad`, `triplequad`, `integral2`
- [x] `ode45` (Dormand-Prince) and `ode23` (Bogacki-Shampine) with `[t, y]` output and dense interpolation for multi-point `tspan`
- [x] `optimset`/`optimget` and `odeset`/`odeget` option structs; `TolX`, `TolFun`, `MaxIter`, `MaxFunEvals` honoured by `fzero`, `fminbnd`, `fminsearch`, `fminunc`, `fsolve`, and `RelTol`, `AbsTol`, `InitialStep`, `MaxStep`, `Refine` by `ode45`/`ode23`
- [x] `quadcc` (tolerances, singularities, infinite limits) and `quad_options`
- [ ] **(M)** `Display`/`OutputFcn`/`Events`, solution-struct output; **(M-L)** `lsode`, stiff solvers, DAE solvers

## Octave mathematical function reference

The following catalog indexes the mathematical and numerical categories of the
[Octave-Forge core function overview](https://octave.sourceforge.io/octave/overview.html).
Each function links to its Octave documentation. This reference includes existing
implementations as well as future work; the checkboxes above describe currently
supported subsets. A category checkbox below tracks completing and reviewing Octave
compatibility for the listed functions, not whether any implementation exists.
Some categories depend on currently unsupported capabilities such as N-D arrays or
true sparse storage (the sparse API is dense-backed).

- [x] **Bit Manipulations**
  [`bitset`](https://octave.sourceforge.io/octave/function/bitset.html), [`bitget`](https://octave.sourceforge.io/octave/function/bitget.html), [`bitand`](https://octave.sourceforge.io/octave/function/bitand.html), [`bitor`](https://octave.sourceforge.io/octave/function/bitor.html),
  [`bitxor`](https://octave.sourceforge.io/octave/function/bitxor.html), [`bitcmp`](https://octave.sourceforge.io/octave/function/bitcmp.html), [`bitshift`](https://octave.sourceforge.io/octave/function/bitshift.html).

- [ ] **Predicates for Numeric Objects**
  [`isnumeric`](https://octave.sourceforge.io/octave/function/isnumeric.html), [`islogical`](https://octave.sourceforge.io/octave/function/islogical.html), [`isfloat`](https://octave.sourceforge.io/octave/function/isfloat.html), [`isreal`](https://octave.sourceforge.io/octave/function/isreal.html),
  [`iscomplex`](https://octave.sourceforge.io/octave/function/iscomplex.html), [`ismatrix`](https://octave.sourceforge.io/octave/function/ismatrix.html), [`isvector`](https://octave.sourceforge.io/octave/function/isvector.html), [`isrow`](https://octave.sourceforge.io/octave/function/isrow.html),
  [`iscolumn`](https://octave.sourceforge.io/octave/function/iscolumn.html), [`isscalar`](https://octave.sourceforge.io/octave/function/isscalar.html), [`issquare`](https://octave.sourceforge.io/octave/function/issquare.html), [`issymmetric`](https://octave.sourceforge.io/octave/function/issymmetric.html),
  [`ishermitian`](https://octave.sourceforge.io/octave/function/ishermitian.html), [`isdefinite`](https://octave.sourceforge.io/octave/function/isdefinite.html), [`isbanded`](https://octave.sourceforge.io/octave/function/isbanded.html), [`isdiag`](https://octave.sourceforge.io/octave/function/isdiag.html),
  [`istril`](https://octave.sourceforge.io/octave/function/istril.html), [`istriu`](https://octave.sourceforge.io/octave/function/istriu.html), [`isprime`](https://octave.sourceforge.io/octave/function/isprime.html).
  _Remaining: complex structure tests (S); `islogical` needs a logical type (L)._

- [x] **Finding Elements and Checking Conditions**
  [`any`](https://octave.sourceforge.io/octave/function/any.html), [`all`](https://octave.sourceforge.io/octave/function/all.html), [`xor`](https://octave.sourceforge.io/octave/function/xor.html), [`diff`](https://octave.sourceforge.io/octave/function/diff.html),
  [`isinf`](https://octave.sourceforge.io/octave/function/isinf.html), [`isnan`](https://octave.sourceforge.io/octave/function/isnan.html), [`isfinite`](https://octave.sourceforge.io/octave/function/isfinite.html), [`common_size`](https://octave.sourceforge.io/octave/function/common_size.html),
  [`find`](https://octave.sourceforge.io/octave/function/find.html), [`lookup`](https://octave.sourceforge.io/octave/function/lookup.html).

- [x] **Rearranging Matrices**
  [`fliplr`](https://octave.sourceforge.io/octave/function/fliplr.html), [`flipud`](https://octave.sourceforge.io/octave/function/flipud.html), [`flip`](https://octave.sourceforge.io/octave/function/flip.html), [`rot90`](https://octave.sourceforge.io/octave/function/rot90.html),
  [`rotdim`](https://octave.sourceforge.io/octave/function/rotdim.html), [`cat`](https://octave.sourceforge.io/octave/function/cat.html), [`horzcat`](https://octave.sourceforge.io/octave/function/horzcat.html), [`vertcat`](https://octave.sourceforge.io/octave/function/vertcat.html),
  [`permute`](https://octave.sourceforge.io/octave/function/permute.html), [`ipermute`](https://octave.sourceforge.io/octave/function/ipermute.html), [`reshape`](https://octave.sourceforge.io/octave/function/reshape.html), [`resize`](https://octave.sourceforge.io/octave/function/resize.html),
  [`circshift`](https://octave.sourceforge.io/octave/function/circshift.html), [`shift`](https://octave.sourceforge.io/octave/function/shift.html), [`shiftdim`](https://octave.sourceforge.io/octave/function/shiftdim.html), [`sort`](https://octave.sourceforge.io/octave/function/sort.html),
  [`sortrows`](https://octave.sourceforge.io/octave/function/sortrows.html), [`issorted`](https://octave.sourceforge.io/octave/function/issorted.html), [`nth_element`](https://octave.sourceforge.io/octave/function/nth_element.html), [`tril`](https://octave.sourceforge.io/octave/function/tril.html),
  [`vec`](https://octave.sourceforge.io/octave/function/vec.html), [`vech`](https://octave.sourceforge.io/octave/function/vech.html), [`prepad`](https://octave.sourceforge.io/octave/function/prepad.html), [`postpad`](https://octave.sourceforge.io/octave/function/postpad.html),
  [`diag`](https://octave.sourceforge.io/octave/function/diag.html), [`blkdiag`](https://octave.sourceforge.io/octave/function/blkdiag.html).

- [x] **Special Utility Matrices**
  [`eye`](https://octave.sourceforge.io/octave/function/eye.html), [`ones`](https://octave.sourceforge.io/octave/function/ones.html), [`zeros`](https://octave.sourceforge.io/octave/function/zeros.html), [`repmat`](https://octave.sourceforge.io/octave/function/repmat.html),
  [`repelems`](https://octave.sourceforge.io/octave/function/repelems.html), [`linspace`](https://octave.sourceforge.io/octave/function/linspace.html), [`logspace`](https://octave.sourceforge.io/octave/function/logspace.html), [`rand`](https://octave.sourceforge.io/octave/function/rand.html),
  [`randi`](https://octave.sourceforge.io/octave/function/randi.html), [`randn`](https://octave.sourceforge.io/octave/function/randn.html), [`rande`](https://octave.sourceforge.io/octave/function/rande.html), [`randp`](https://octave.sourceforge.io/octave/function/randp.html),
  [`randg`](https://octave.sourceforge.io/octave/function/randg.html), [`randperm`](https://octave.sourceforge.io/octave/function/randperm.html).

- [ ] **Famous Matrices**
  [`gallery`](https://octave.sourceforge.io/octave/function/gallery.html), [`hadamard`](https://octave.sourceforge.io/octave/function/hadamard.html), [`hankel`](https://octave.sourceforge.io/octave/function/hankel.html), [`hilb`](https://octave.sourceforge.io/octave/function/hilb.html),
  [`invhilb`](https://octave.sourceforge.io/octave/function/invhilb.html), [`magic`](https://octave.sourceforge.io/octave/function/magic.html), [`pascal`](https://octave.sourceforge.io/octave/function/pascal.html), [`rosser`](https://octave.sourceforge.io/octave/function/rosser.html),
  [`toeplitz`](https://octave.sourceforge.io/octave/function/toeplitz.html), [`vander`](https://octave.sourceforge.io/octave/function/vander.html), [`wilkinson`](https://octave.sourceforge.io/octave/function/wilkinson.html).
  _Remaining: random and sparse `gallery` families; complex `toeplitz` and `hankel` (S)._

- [x] **Exponents and Logarithms**
  [`exp`](https://octave.sourceforge.io/octave/function/exp.html), [`expm1`](https://octave.sourceforge.io/octave/function/expm1.html), [`log`](https://octave.sourceforge.io/octave/function/log.html), [`reallog`](https://octave.sourceforge.io/octave/function/reallog.html),
  [`log1p`](https://octave.sourceforge.io/octave/function/log1p.html), [`log10`](https://octave.sourceforge.io/octave/function/log10.html), [`log2`](https://octave.sourceforge.io/octave/function/log2.html), [`pow2`](https://octave.sourceforge.io/octave/function/pow2.html),
  [`nextpow2`](https://octave.sourceforge.io/octave/function/nextpow2.html), [`realpow`](https://octave.sourceforge.io/octave/function/realpow.html), [`sqrt`](https://octave.sourceforge.io/octave/function/sqrt.html), [`realsqrt`](https://octave.sourceforge.io/octave/function/realsqrt.html),
  [`cbrt`](https://octave.sourceforge.io/octave/function/cbrt.html), [`nthroot`](https://octave.sourceforge.io/octave/function/nthroot.html).

- [x] **Complex Arithmetic**
  [`abs`](https://octave.sourceforge.io/octave/function/abs.html), [`arg`](https://octave.sourceforge.io/octave/function/arg.html), [`conj`](https://octave.sourceforge.io/octave/function/conj.html), [`cplxpair`](https://octave.sourceforge.io/octave/function/cplxpair.html),
  [`imag`](https://octave.sourceforge.io/octave/function/imag.html), [`real`](https://octave.sourceforge.io/octave/function/real.html).

- [x] **Trigonometry**
  [`deg2rad`](https://octave.sourceforge.io/octave/function/deg2rad.html), [`rad2deg`](https://octave.sourceforge.io/octave/function/rad2deg.html), [`sin`](https://octave.sourceforge.io/octave/function/sin.html), [`cos`](https://octave.sourceforge.io/octave/function/cos.html),
  [`tan`](https://octave.sourceforge.io/octave/function/tan.html), [`sec`](https://octave.sourceforge.io/octave/function/sec.html), [`csc`](https://octave.sourceforge.io/octave/function/csc.html), [`cot`](https://octave.sourceforge.io/octave/function/cot.html),
  [`asin`](https://octave.sourceforge.io/octave/function/asin.html), [`acos`](https://octave.sourceforge.io/octave/function/acos.html), [`atan`](https://octave.sourceforge.io/octave/function/atan.html), [`asec`](https://octave.sourceforge.io/octave/function/asec.html),
  [`acsc`](https://octave.sourceforge.io/octave/function/acsc.html), [`acot`](https://octave.sourceforge.io/octave/function/acot.html), [`sinh`](https://octave.sourceforge.io/octave/function/sinh.html), [`cosh`](https://octave.sourceforge.io/octave/function/cosh.html),
  [`tanh`](https://octave.sourceforge.io/octave/function/tanh.html), [`sech`](https://octave.sourceforge.io/octave/function/sech.html), [`csch`](https://octave.sourceforge.io/octave/function/csch.html), [`coth`](https://octave.sourceforge.io/octave/function/coth.html),
  [`asinh`](https://octave.sourceforge.io/octave/function/asinh.html), [`acosh`](https://octave.sourceforge.io/octave/function/acosh.html), [`atanh`](https://octave.sourceforge.io/octave/function/atanh.html), [`asech`](https://octave.sourceforge.io/octave/function/asech.html),
  [`acsch`](https://octave.sourceforge.io/octave/function/acsch.html), [`acoth`](https://octave.sourceforge.io/octave/function/acoth.html), [`atan2`](https://octave.sourceforge.io/octave/function/atan2.html), [`sind`](https://octave.sourceforge.io/octave/function/sind.html),
  [`cosd`](https://octave.sourceforge.io/octave/function/cosd.html), [`tand`](https://octave.sourceforge.io/octave/function/tand.html), [`secd`](https://octave.sourceforge.io/octave/function/secd.html), [`cscd`](https://octave.sourceforge.io/octave/function/cscd.html),
  [`cotd`](https://octave.sourceforge.io/octave/function/cotd.html), [`asind`](https://octave.sourceforge.io/octave/function/asind.html), [`acosd`](https://octave.sourceforge.io/octave/function/acosd.html), [`atand`](https://octave.sourceforge.io/octave/function/atand.html),
  [`atan2d`](https://octave.sourceforge.io/octave/function/atan2d.html), [`asecd`](https://octave.sourceforge.io/octave/function/asecd.html), [`acscd`](https://octave.sourceforge.io/octave/function/acscd.html), [`acotd`](https://octave.sourceforge.io/octave/function/acotd.html).

- [x] **Sums and Products**
  [`sum`](https://octave.sourceforge.io/octave/function/sum.html), [`prod`](https://octave.sourceforge.io/octave/function/prod.html), [`cumsum`](https://octave.sourceforge.io/octave/function/cumsum.html), [`cumprod`](https://octave.sourceforge.io/octave/function/cumprod.html),
  [`sumsq`](https://octave.sourceforge.io/octave/function/sumsq.html).

- [ ] **Utility Functions**
  [`ceil`](https://octave.sourceforge.io/octave/function/ceil.html), [`fix`](https://octave.sourceforge.io/octave/function/fix.html), [`floor`](https://octave.sourceforge.io/octave/function/floor.html), [`round`](https://octave.sourceforge.io/octave/function/round.html),
  [`roundb`](https://octave.sourceforge.io/octave/function/roundb.html), [`max`](https://octave.sourceforge.io/octave/function/max.html), [`min`](https://octave.sourceforge.io/octave/function/min.html), [`cummax`](https://octave.sourceforge.io/octave/function/cummax.html),
  [`cummin`](https://octave.sourceforge.io/octave/function/cummin.html), [`hypot`](https://octave.sourceforge.io/octave/function/hypot.html), [`gradient`](https://octave.sourceforge.io/octave/function/gradient.html), [`dot`](https://octave.sourceforge.io/octave/function/dot.html),
  [`cross`](https://octave.sourceforge.io/octave/function/cross.html), [`divergence`](https://octave.sourceforge.io/octave/function/divergence.html), [`curl`](https://octave.sourceforge.io/octave/function/curl.html), [`del2`](https://octave.sourceforge.io/octave/function/del2.html),
  [`factorial`](https://octave.sourceforge.io/octave/function/factorial.html), [`factor`](https://octave.sourceforge.io/octave/function/factor.html), [`gcd`](https://octave.sourceforge.io/octave/function/gcd.html), [`lcm`](https://octave.sourceforge.io/octave/function/lcm.html),
  [`chop`](https://octave.sourceforge.io/octave/function/chop.html), [`rem`](https://octave.sourceforge.io/octave/function/rem.html), [`mod`](https://octave.sourceforge.io/octave/function/mod.html), [`primes`](https://octave.sourceforge.io/octave/function/primes.html),
  [`list_primes`](https://octave.sourceforge.io/octave/function/list_primes.html), [`sign`](https://octave.sourceforge.io/octave/function/sign.html), [`signbit`](https://octave.sourceforge.io/octave/function/signbit.html).
  _Remaining: 3-D `divergence` and `curl` (L, needs N-D arrays)._

- [ ] **Special Functions**
  [`airy`](https://octave.sourceforge.io/octave/function/airy.html), [`besselj`](https://octave.sourceforge.io/octave/function/besselj.html), [`beta`](https://octave.sourceforge.io/octave/function/beta.html), [`betainc`](https://octave.sourceforge.io/octave/function/betainc.html),
  [`betaincinv`](https://octave.sourceforge.io/octave/function/betaincinv.html), [`betaln`](https://octave.sourceforge.io/octave/function/betaln.html), [`bincoeff`](https://octave.sourceforge.io/octave/function/bincoeff.html), [`commutation_matrix`](https://octave.sourceforge.io/octave/function/commutation_matrix.html),
  [`duplication_matrix`](https://octave.sourceforge.io/octave/function/duplication_matrix.html), [`dawson`](https://octave.sourceforge.io/octave/function/dawson.html), [`ellipj`](https://octave.sourceforge.io/octave/function/ellipj.html), [`ellipke`](https://octave.sourceforge.io/octave/function/ellipke.html),
  [`erf`](https://octave.sourceforge.io/octave/function/erf.html), [`erfc`](https://octave.sourceforge.io/octave/function/erfc.html), [`erfcx`](https://octave.sourceforge.io/octave/function/erfcx.html), [`erfi`](https://octave.sourceforge.io/octave/function/erfi.html),
  [`erfinv`](https://octave.sourceforge.io/octave/function/erfinv.html), [`erfcinv`](https://octave.sourceforge.io/octave/function/erfcinv.html), [`expint`](https://octave.sourceforge.io/octave/function/expint.html), [`gamma`](https://octave.sourceforge.io/octave/function/gamma.html),
  [`gammainc`](https://octave.sourceforge.io/octave/function/gammainc.html), [`legendre`](https://octave.sourceforge.io/octave/function/legendre.html), [`lgamma`](https://octave.sourceforge.io/octave/function/lgamma.html), [`psi`](https://octave.sourceforge.io/octave/function/psi.html).
  _Remaining: complex arguments for Bessel and Airy functions (M); `besselh` returns complex values via the dynamic backend._

- [x] **Rational Approximations**
  [`rat`](https://octave.sourceforge.io/octave/function/rat.html), [`rats`](https://octave.sourceforge.io/octave/function/rats.html).

- [x] **Coordinate Transformations**
  [`cart2pol`](https://octave.sourceforge.io/octave/function/cart2pol.html), [`pol2cart`](https://octave.sourceforge.io/octave/function/pol2cart.html), [`cart2sph`](https://octave.sourceforge.io/octave/function/cart2sph.html), [`sph2cart`](https://octave.sourceforge.io/octave/function/sph2cart.html).

- [x] **Mathematical Constants**
  [`e`](https://octave.sourceforge.io/octave/function/e.html), [`pi`](https://octave.sourceforge.io/octave/function/pi.html), [`I`](https://octave.sourceforge.io/octave/function/I.html), [`Inf`](https://octave.sourceforge.io/octave/function/Inf.html),
  [`NaN`](https://octave.sourceforge.io/octave/function/NaN.html), [`eps`](https://octave.sourceforge.io/octave/function/eps.html), [`realmax`](https://octave.sourceforge.io/octave/function/realmax.html), [`realmin`](https://octave.sourceforge.io/octave/function/realmin.html).

- [ ] **Basic Matrix Functions**
  [`balance`](https://octave.sourceforge.io/octave/function/balance.html), [`bandwidth`](https://octave.sourceforge.io/octave/function/bandwidth.html), [`cond`](https://octave.sourceforge.io/octave/function/cond.html), [`condeig`](https://octave.sourceforge.io/octave/function/condeig.html),
  [`det`](https://octave.sourceforge.io/octave/function/det.html), [`eig`](https://octave.sourceforge.io/octave/function/eig.html), [`givens`](https://octave.sourceforge.io/octave/function/givens.html), [`planerot`](https://octave.sourceforge.io/octave/function/planerot.html),
  [`inv`](https://octave.sourceforge.io/octave/function/inv.html), [`linsolve`](https://octave.sourceforge.io/octave/function/linsolve.html), [`matrix_type`](https://octave.sourceforge.io/octave/function/matrix_type.html), [`norm`](https://octave.sourceforge.io/octave/function/norm.html),
  [`null`](https://octave.sourceforge.io/octave/function/null.html), [`orth`](https://octave.sourceforge.io/octave/function/orth.html), [`mgorth`](https://octave.sourceforge.io/octave/function/mgorth.html), [`pinv`](https://octave.sourceforge.io/octave/function/pinv.html),
  [`rank`](https://octave.sourceforge.io/octave/function/rank.html), [`rcond`](https://octave.sourceforge.io/octave/function/rcond.html), [`trace`](https://octave.sourceforge.io/octave/function/trace.html), [`rref`](https://octave.sourceforge.io/octave/function/rref.html).
  _Remaining: generalized `balance` (M), sign of `givens(0, y)` for negative `y` (S)._

- [ ] **Matrix Factorizations**
  [`chol`](https://octave.sourceforge.io/octave/function/chol.html), [`cholinv`](https://octave.sourceforge.io/octave/function/cholinv.html), [`chol2inv`](https://octave.sourceforge.io/octave/function/chol2inv.html), [`cholupdate`](https://octave.sourceforge.io/octave/function/cholupdate.html),
  [`cholinsert`](https://octave.sourceforge.io/octave/function/cholinsert.html), [`choldelete`](https://octave.sourceforge.io/octave/function/choldelete.html), [`cholshift`](https://octave.sourceforge.io/octave/function/cholshift.html), [`hess`](https://octave.sourceforge.io/octave/function/hess.html),
  [`lu`](https://octave.sourceforge.io/octave/function/lu.html), [`luupdate`](https://octave.sourceforge.io/octave/function/luupdate.html), [`qr`](https://octave.sourceforge.io/octave/function/qr.html), [`qrupdate`](https://octave.sourceforge.io/octave/function/qrupdate.html),
  [`qrinsert`](https://octave.sourceforge.io/octave/function/qrinsert.html), [`qrdelete`](https://octave.sourceforge.io/octave/function/qrdelete.html), [`qrshift`](https://octave.sourceforge.io/octave/function/qrshift.html), [`qz`](https://octave.sourceforge.io/octave/function/qz.html),
  [`qzhess`](https://octave.sourceforge.io/octave/function/qzhess.html), [`schur`](https://octave.sourceforge.io/octave/function/schur.html), [`rsf2csf`](https://octave.sourceforge.io/octave/function/rsf2csf.html), [`ordschur`](https://octave.sourceforge.io/octave/function/ordschur.html),
  [`subspace`](https://octave.sourceforge.io/octave/function/subspace.html), [`svd`](https://octave.sourceforge.io/octave/function/svd.html), [`svd_driver`](https://octave.sourceforge.io/octave/function/svd_driver.html), [`housh`](https://octave.sourceforge.io/octave/function/housh.html),
  [`krylov`](https://octave.sourceforge.io/octave/function/krylov.html).
  _Remaining: `qz`, `ordschur`, ordered `schur` (M); `lu` pivot ties (S)._

- [ ] **Functions of a Matrix**
  [`expm`](https://octave.sourceforge.io/octave/function/expm.html), [`logm`](https://octave.sourceforge.io/octave/function/logm.html), [`sqrtm`](https://octave.sourceforge.io/octave/function/sqrtm.html), [`kron`](https://octave.sourceforge.io/octave/function/kron.html),
  [`blkmm`](https://octave.sourceforge.io/octave/function/blkmm.html), [`sylvester`](https://octave.sourceforge.io/octave/function/sylvester.html).
  _Remaining: complex `sqrtm` and `logm` (M); multi-page `blkmm` (L)._

- [x] **Specialized Solvers**
  [`bicg`](https://octave.sourceforge.io/octave/function/bicg.html), [`bicgstab`](https://octave.sourceforge.io/octave/function/bicgstab.html), [`cgs`](https://octave.sourceforge.io/octave/function/cgs.html), [`gmres`](https://octave.sourceforge.io/octave/function/gmres.html),
  [`qmr`](https://octave.sourceforge.io/octave/function/qmr.html).

- [x] **Basic Vectorization**
  [`vectorize`](https://octave.sourceforge.io/octave/function/vectorize.html).
  _Uses the dynamic backend._

- [x] **Broadcasting**
  [`bsxfun`](https://octave.sourceforge.io/octave/function/bsxfun.html).

- [x] **Function Application**
  [`arrayfun`](https://octave.sourceforge.io/octave/function/arrayfun.html), [`spfun`](https://octave.sourceforge.io/octave/function/spfun.html), [`cellfun`](https://octave.sourceforge.io/octave/function/cellfun.html), [`structfun`](https://octave.sourceforge.io/octave/function/structfun.html).
  _`spfun` returns a full matrix; all use the dynamic backend._

- [x] **Accumulation**
  [`accumarray`](https://octave.sourceforge.io/octave/function/accumarray.html), [`accumdim`](https://octave.sourceforge.io/octave/function/accumdim.html).

- [x] **Solvers**
  [`fsolve`](https://octave.sourceforge.io/octave/function/fsolve.html), [`fzero`](https://octave.sourceforge.io/octave/function/fzero.html).

- [x] **Minimizers**
  [`fminbnd`](https://octave.sourceforge.io/octave/function/fminbnd.html), [`fminunc`](https://octave.sourceforge.io/octave/function/fminunc.html), [`fminsearch`](https://octave.sourceforge.io/octave/function/fminsearch.html).

- [ ] **Creation and Manipulation of Sparse Matrices**
  [`spdiags`](https://octave.sourceforge.io/octave/function/spdiags.html), [`speye`](https://octave.sourceforge.io/octave/function/speye.html), [`spones`](https://octave.sourceforge.io/octave/function/spones.html), [`sprand`](https://octave.sourceforge.io/octave/function/sprand.html),
  [`sprandn`](https://octave.sourceforge.io/octave/function/sprandn.html), [`sprandsym`](https://octave.sourceforge.io/octave/function/sprandsym.html), [`full`](https://octave.sourceforge.io/octave/function/full.html), [`spalloc`](https://octave.sourceforge.io/octave/function/spalloc.html),
  [`sparse`](https://octave.sourceforge.io/octave/function/sparse.html), [`spconvert`](https://octave.sourceforge.io/octave/function/spconvert.html), [`issparse`](https://octave.sourceforge.io/octave/function/issparse.html), [`nnz`](https://octave.sourceforge.io/octave/function/nnz.html),
  [`nonzeros`](https://octave.sourceforge.io/octave/function/nonzeros.html), [`nzmax`](https://octave.sourceforge.io/octave/function/nzmax.html), [`spstats`](https://octave.sourceforge.io/octave/function/spstats.html), [`spy`](https://octave.sourceforge.io/octave/function/spy.html),
  [`etree`](https://octave.sourceforge.io/octave/function/etree.html), [`etreeplot`](https://octave.sourceforge.io/octave/function/etreeplot.html), [`gplot`](https://octave.sourceforge.io/octave/function/gplot.html), [`treeplot`](https://octave.sourceforge.io/octave/function/treeplot.html),
  [`treelayout`](https://octave.sourceforge.io/octave/function/treelayout.html), [`sparse_auto_mutate`](https://octave.sourceforge.io/octave/function/sparse_auto_mutate.html), [`amd`](https://octave.sourceforge.io/octave/function/amd.html), [`ccolamd`](https://octave.sourceforge.io/octave/function/ccolamd.html),
  [`colamd`](https://octave.sourceforge.io/octave/function/colamd.html), [`colperm`](https://octave.sourceforge.io/octave/function/colperm.html), [`csymamd`](https://octave.sourceforge.io/octave/function/csymamd.html), [`dmperm`](https://octave.sourceforge.io/octave/function/dmperm.html),
  [`symamd`](https://octave.sourceforge.io/octave/function/symamd.html), [`symrcm`](https://octave.sourceforge.io/octave/function/symrcm.html).
  _Remaining: `spy`, `etreeplot`, `gplot`, `treeplot` (S-M), `sparse_auto_mutate` (L); the other functions use dense storage, so `issparse` always returns 0._

- [ ] **Linear Algebra on Sparse Matrices**
  [`normest`](https://octave.sourceforge.io/octave/function/normest.html), [`normest1`](https://octave.sourceforge.io/octave/function/normest1.html), [`condest`](https://octave.sourceforge.io/octave/function/condest.html), [`spparms`](https://octave.sourceforge.io/octave/function/spparms.html),
  [`sprank`](https://octave.sourceforge.io/octave/function/sprank.html), [`symbfact`](https://octave.sourceforge.io/octave/function/symbfact.html), [`spaugment`](https://octave.sourceforge.io/octave/function/spaugment.html), [`eigs`](https://octave.sourceforge.io/octave/function/eigs.html),
  [`svds`](https://octave.sourceforge.io/octave/function/svds.html).
  _Remaining: `spparms`, generalized `eigs` (M)._

- [x] **Iterative Techniques Applied to Sparse Matrices**
  [`pcg`](https://octave.sourceforge.io/octave/function/pcg.html), [`pcr`](https://octave.sourceforge.io/octave/function/pcr.html), [`ichol`](https://octave.sourceforge.io/octave/function/ichol.html), [`ilu`](https://octave.sourceforge.io/octave/function/ilu.html).

- [x] **Functions of One Variable**
  [`quad`](https://octave.sourceforge.io/octave/function/quad.html), [`quad_options`](https://octave.sourceforge.io/octave/function/quad_options.html), [`quadv`](https://octave.sourceforge.io/octave/function/quadv.html), [`quadl`](https://octave.sourceforge.io/octave/function/quadl.html),
  [`quadgk`](https://octave.sourceforge.io/octave/function/quadgk.html), [`quadcc`](https://octave.sourceforge.io/octave/function/quadcc.html), [`trapz`](https://octave.sourceforge.io/octave/function/trapz.html), [`cumtrapz`](https://octave.sourceforge.io/octave/function/cumtrapz.html).

- [x] **Orthogonal Collocation**
  [`colloc`](https://octave.sourceforge.io/octave/function/colloc.html).

- [x] **Functions of Multiple Variables**
  [`dblquad`](https://octave.sourceforge.io/octave/function/dblquad.html), [`triplequad`](https://octave.sourceforge.io/octave/function/triplequad.html).

- [ ] **Ordinary Differential Equations**
  [`lsode`](https://octave.sourceforge.io/octave/function/lsode.html), [`lsode_options`](https://octave.sourceforge.io/octave/function/lsode_options.html), [`ode45`](https://octave.sourceforge.io/octave/function/ode45.html), [`ode23`](https://octave.sourceforge.io/octave/function/ode23.html),
  [`odeset`](https://octave.sourceforge.io/octave/function/odeset.html), [`odeget`](https://octave.sourceforge.io/octave/function/odeget.html), [`odeplot`](https://octave.sourceforge.io/octave/function/odeplot.html).
  _Remaining: `lsode`, `lsode_options` (M-L), `odeplot` (S-M)._

- [ ] **Differential-Algebraic Equations**
  [`daspk`](https://octave.sourceforge.io/octave/function/daspk.html), [`daspk_options`](https://octave.sourceforge.io/octave/function/daspk_options.html), [`dassl`](https://octave.sourceforge.io/octave/function/dassl.html), [`dassl_options`](https://octave.sourceforge.io/octave/function/dassl_options.html),
  [`dasrt`](https://octave.sourceforge.io/octave/function/dasrt.html), [`dasrt_options`](https://octave.sourceforge.io/octave/function/dasrt_options.html).
  _Remaining: all (M-L)._

- [x] **Linear Programming**
  [`glpk`](https://octave.sourceforge.io/octave/function/glpk.html).

- [x] **Quadratic Programming**
  [`qp`](https://octave.sourceforge.io/octave/function/qp.html), [`pqpnonneg`](https://octave.sourceforge.io/octave/function/pqpnonneg.html).

- [x] **Nonlinear Programming**
  [`sqp`](https://octave.sourceforge.io/octave/function/sqp.html).

- [x] **Linear Least Squares**
  [`ols`](https://octave.sourceforge.io/octave/function/ols.html), [`gls`](https://octave.sourceforge.io/octave/function/gls.html), [`lsqnonneg`](https://octave.sourceforge.io/octave/function/lsqnonneg.html), [`lscov`](https://octave.sourceforge.io/octave/function/lscov.html),
  [`optimset`](https://octave.sourceforge.io/octave/function/optimset.html), [`optimget`](https://octave.sourceforge.io/octave/function/optimget.html).

- [x] **Descriptive Statistics**
  [`mean`](https://octave.sourceforge.io/octave/function/mean.html), [`median`](https://octave.sourceforge.io/octave/function/median.html), [`mode`](https://octave.sourceforge.io/octave/function/mode.html), [`range`](https://octave.sourceforge.io/octave/function/range.html),
  [`iqr`](https://octave.sourceforge.io/octave/function/iqr.html), [`meansq`](https://octave.sourceforge.io/octave/function/meansq.html), [`std`](https://octave.sourceforge.io/octave/function/std.html), [`var`](https://octave.sourceforge.io/octave/function/var.html),
  [`skewness`](https://octave.sourceforge.io/octave/function/skewness.html), [`kurtosis`](https://octave.sourceforge.io/octave/function/kurtosis.html), [`moment`](https://octave.sourceforge.io/octave/function/moment.html), [`quantile`](https://octave.sourceforge.io/octave/function/quantile.html),
  [`prctile`](https://octave.sourceforge.io/octave/function/prctile.html), [`statistics`](https://octave.sourceforge.io/octave/function/statistics.html).

- [x] **Basic Statistical Functions**
  [`center`](https://octave.sourceforge.io/octave/function/center.html), [`zscore`](https://octave.sourceforge.io/octave/function/zscore.html), [`histc`](https://octave.sourceforge.io/octave/function/histc.html), [`nchoosek`](https://octave.sourceforge.io/octave/function/nchoosek.html),
  [`perms`](https://octave.sourceforge.io/octave/function/perms.html), [`ranks`](https://octave.sourceforge.io/octave/function/ranks.html), [`run_count`](https://octave.sourceforge.io/octave/function/run_count.html), [`runlength`](https://octave.sourceforge.io/octave/function/runlength.html),
  [`probit`](https://octave.sourceforge.io/octave/function/probit.html), [`logit`](https://octave.sourceforge.io/octave/function/logit.html), [`cloglog`](https://octave.sourceforge.io/octave/function/cloglog.html), [`table`](https://octave.sourceforge.io/octave/function/table.html).

- [ ] **Statistical Plots**
  [`qqplot`](https://octave.sourceforge.io/octave/function/qqplot.html), [`ppplot`](https://octave.sourceforge.io/octave/function/ppplot.html).
  _Remaining: both (S-M)._

- [x] **Correlation and Regression Analysis**
  [`cov`](https://octave.sourceforge.io/octave/function/cov.html), [`corr`](https://octave.sourceforge.io/octave/function/corr.html), [`spearman`](https://octave.sourceforge.io/octave/function/spearman.html), [`kendall`](https://octave.sourceforge.io/octave/function/kendall.html),
  [`logistic_regression`](https://octave.sourceforge.io/octave/function/logistic_regression.html).

- [x] **Distributions**
  [`betapdf`](https://octave.sourceforge.io/octave/function/betapdf.html), [`betacdf`](https://octave.sourceforge.io/octave/function/betacdf.html), [`betainv`](https://octave.sourceforge.io/octave/function/betainv.html), [`binopdf`](https://octave.sourceforge.io/octave/function/binopdf.html),
  [`binocdf`](https://octave.sourceforge.io/octave/function/binocdf.html), [`binoinv`](https://octave.sourceforge.io/octave/function/binoinv.html), [`cauchy_pdf`](https://octave.sourceforge.io/octave/function/cauchy_pdf.html), [`cauchy_cdf`](https://octave.sourceforge.io/octave/function/cauchy_cdf.html),
  [`cauchy_inv`](https://octave.sourceforge.io/octave/function/cauchy_inv.html), [`chi2pdf`](https://octave.sourceforge.io/octave/function/chi2pdf.html), [`chi2cdf`](https://octave.sourceforge.io/octave/function/chi2cdf.html), [`chi2inv`](https://octave.sourceforge.io/octave/function/chi2inv.html),
  [`discrete_pdf`](https://octave.sourceforge.io/octave/function/discrete_pdf.html), [`discrete_cdf`](https://octave.sourceforge.io/octave/function/discrete_cdf.html), [`discrete_inv`](https://octave.sourceforge.io/octave/function/discrete_inv.html), [`empirical_pdf`](https://octave.sourceforge.io/octave/function/empirical_pdf.html),
  [`empirical_cdf`](https://octave.sourceforge.io/octave/function/empirical_cdf.html), [`empirical_inv`](https://octave.sourceforge.io/octave/function/empirical_inv.html), [`exppdf`](https://octave.sourceforge.io/octave/function/exppdf.html), [`expcdf`](https://octave.sourceforge.io/octave/function/expcdf.html),
  [`expinv`](https://octave.sourceforge.io/octave/function/expinv.html), [`fpdf`](https://octave.sourceforge.io/octave/function/fpdf.html), [`fcdf`](https://octave.sourceforge.io/octave/function/fcdf.html), [`finv`](https://octave.sourceforge.io/octave/function/finv.html),
  [`gampdf`](https://octave.sourceforge.io/octave/function/gampdf.html), [`gamcdf`](https://octave.sourceforge.io/octave/function/gamcdf.html), [`gaminv`](https://octave.sourceforge.io/octave/function/gaminv.html), [`geopdf`](https://octave.sourceforge.io/octave/function/geopdf.html),
  [`geocdf`](https://octave.sourceforge.io/octave/function/geocdf.html), [`geoinv`](https://octave.sourceforge.io/octave/function/geoinv.html), [`hygepdf`](https://octave.sourceforge.io/octave/function/hygepdf.html), [`hygecdf`](https://octave.sourceforge.io/octave/function/hygecdf.html),
  [`hygeinv`](https://octave.sourceforge.io/octave/function/hygeinv.html), [`kolmogorov_smirnov_cdf`](https://octave.sourceforge.io/octave/function/kolmogorov_smirnov_cdf.html), [`laplace_pdf`](https://octave.sourceforge.io/octave/function/laplace_pdf.html), [`laplace_cdf`](https://octave.sourceforge.io/octave/function/laplace_cdf.html),
  [`laplace_inv`](https://octave.sourceforge.io/octave/function/laplace_inv.html), [`logistic_pdf`](https://octave.sourceforge.io/octave/function/logistic_pdf.html), [`logistic_cdf`](https://octave.sourceforge.io/octave/function/logistic_cdf.html), [`logistic_inv`](https://octave.sourceforge.io/octave/function/logistic_inv.html),
  [`lognpdf`](https://octave.sourceforge.io/octave/function/lognpdf.html), [`logncdf`](https://octave.sourceforge.io/octave/function/logncdf.html), [`logninv`](https://octave.sourceforge.io/octave/function/logninv.html), [`nbinpdf`](https://octave.sourceforge.io/octave/function/nbinpdf.html),
  [`nbincdf`](https://octave.sourceforge.io/octave/function/nbincdf.html), [`nbininv`](https://octave.sourceforge.io/octave/function/nbininv.html), [`normpdf`](https://octave.sourceforge.io/octave/function/normpdf.html), [`normcdf`](https://octave.sourceforge.io/octave/function/normcdf.html),
  [`norminv`](https://octave.sourceforge.io/octave/function/norminv.html), [`poisspdf`](https://octave.sourceforge.io/octave/function/poisspdf.html), [`poisscdf`](https://octave.sourceforge.io/octave/function/poisscdf.html), [`poissinv`](https://octave.sourceforge.io/octave/function/poissinv.html),
  [`stdnormal_pdf`](https://octave.sourceforge.io/octave/function/stdnormal_pdf.html), [`stdnormal_cdf`](https://octave.sourceforge.io/octave/function/stdnormal_cdf.html), [`stdnormal_inv`](https://octave.sourceforge.io/octave/function/stdnormal_inv.html), [`tpdf`](https://octave.sourceforge.io/octave/function/tpdf.html),
  [`tcdf`](https://octave.sourceforge.io/octave/function/tcdf.html), [`tinv`](https://octave.sourceforge.io/octave/function/tinv.html), [`unidpdf`](https://octave.sourceforge.io/octave/function/unidpdf.html), [`unidcdf`](https://octave.sourceforge.io/octave/function/unidcdf.html),
  [`unidinv`](https://octave.sourceforge.io/octave/function/unidinv.html), [`unifpdf`](https://octave.sourceforge.io/octave/function/unifpdf.html), [`unifcdf`](https://octave.sourceforge.io/octave/function/unifcdf.html), [`unifinv`](https://octave.sourceforge.io/octave/function/unifinv.html),
  [`wblpdf`](https://octave.sourceforge.io/octave/function/wblpdf.html), [`wblcdf`](https://octave.sourceforge.io/octave/function/wblcdf.html), [`wblinv`](https://octave.sourceforge.io/octave/function/wblinv.html).

- [ ] **Tests**
  [`anova`](https://octave.sourceforge.io/octave/function/anova.html), [`bartlett_test`](https://octave.sourceforge.io/octave/function/bartlett_test.html), [`chisquare_test_homogeneity`](https://octave.sourceforge.io/octave/function/chisquare_test_homogeneity.html), [`chisquare_test_independence`](https://octave.sourceforge.io/octave/function/chisquare_test_independence.html),
  [`cor_test`](https://octave.sourceforge.io/octave/function/cor_test.html), [`f_test_regression`](https://octave.sourceforge.io/octave/function/f_test_regression.html), [`hotelling_test`](https://octave.sourceforge.io/octave/function/hotelling_test.html), [`hotelling_test_2`](https://octave.sourceforge.io/octave/function/hotelling_test_2.html),
  [`kolmogorov_smirnov_test`](https://octave.sourceforge.io/octave/function/kolmogorov_smirnov_test.html), [`kolmogorov_smirnov_test_2`](https://octave.sourceforge.io/octave/function/kolmogorov_smirnov_test_2.html), [`kruskal_wallis_test`](https://octave.sourceforge.io/octave/function/kruskal_wallis_test.html), [`manova`](https://octave.sourceforge.io/octave/function/manova.html),
  [`mcnemar_test`](https://octave.sourceforge.io/octave/function/mcnemar_test.html), [`prop_test_2`](https://octave.sourceforge.io/octave/function/prop_test_2.html), [`run_test`](https://octave.sourceforge.io/octave/function/run_test.html), [`sign_test`](https://octave.sourceforge.io/octave/function/sign_test.html),
  [`t_test`](https://octave.sourceforge.io/octave/function/t_test.html), [`t_test_2`](https://octave.sourceforge.io/octave/function/t_test_2.html), [`t_test_regression`](https://octave.sourceforge.io/octave/function/t_test_regression.html), [`u_test`](https://octave.sourceforge.io/octave/function/u_test.html),
  [`var_test`](https://octave.sourceforge.io/octave/function/var_test.html), [`welch_test`](https://octave.sourceforge.io/octave/function/welch_test.html), [`wilcoxon_test`](https://octave.sourceforge.io/octave/function/wilcoxon_test.html), [`z_test`](https://octave.sourceforge.io/octave/function/z_test.html),
  [`z_test_2`](https://octave.sourceforge.io/octave/function/z_test_2.html).
  _Remaining: `kolmogorov_smirnov_test`, `manova` and one-sided alternatives (S); script calls compute two-sided p-values only._

- [x] **Random Number Generation**
  [`betarnd`](https://octave.sourceforge.io/octave/function/betarnd.html), [`binornd`](https://octave.sourceforge.io/octave/function/binornd.html), [`cauchy_rnd`](https://octave.sourceforge.io/octave/function/cauchy_rnd.html), [`chi2rnd`](https://octave.sourceforge.io/octave/function/chi2rnd.html),
  [`discrete_rnd`](https://octave.sourceforge.io/octave/function/discrete_rnd.html), [`empirical_rnd`](https://octave.sourceforge.io/octave/function/empirical_rnd.html), [`exprnd`](https://octave.sourceforge.io/octave/function/exprnd.html), [`frnd`](https://octave.sourceforge.io/octave/function/frnd.html),
  [`gamrnd`](https://octave.sourceforge.io/octave/function/gamrnd.html), [`geornd`](https://octave.sourceforge.io/octave/function/geornd.html), [`hygernd`](https://octave.sourceforge.io/octave/function/hygernd.html), [`laplace_rnd`](https://octave.sourceforge.io/octave/function/laplace_rnd.html),
  [`logistic_rnd`](https://octave.sourceforge.io/octave/function/logistic_rnd.html), [`lognrnd`](https://octave.sourceforge.io/octave/function/lognrnd.html), [`nbinrnd`](https://octave.sourceforge.io/octave/function/nbinrnd.html), [`normrnd`](https://octave.sourceforge.io/octave/function/normrnd.html),
  [`poissrnd`](https://octave.sourceforge.io/octave/function/poissrnd.html), [`stdnormal_rnd`](https://octave.sourceforge.io/octave/function/stdnormal_rnd.html), [`trnd`](https://octave.sourceforge.io/octave/function/trnd.html), [`unidrnd`](https://octave.sourceforge.io/octave/function/unidrnd.html),
  [`unifrnd`](https://octave.sourceforge.io/octave/function/unifrnd.html), [`wblrnd`](https://octave.sourceforge.io/octave/function/wblrnd.html), [`wienrnd`](https://octave.sourceforge.io/octave/function/wienrnd.html).

- [x] **Set Operations: General**
  [`unique`](https://octave.sourceforge.io/octave/function/unique.html).

- [x] **Set Operations**
  [`intersect`](https://octave.sourceforge.io/octave/function/intersect.html), [`union`](https://octave.sourceforge.io/octave/function/union.html), [`setdiff`](https://octave.sourceforge.io/octave/function/setdiff.html), [`setxor`](https://octave.sourceforge.io/octave/function/setxor.html),
  [`ismember`](https://octave.sourceforge.io/octave/function/ismember.html), [`powerset`](https://octave.sourceforge.io/octave/function/powerset.html).
  _Options, character and cellstr forms and `powerset` use the dynamic backend._

- [x] **Evaluating Polynomials**
  [`polyval`](https://octave.sourceforge.io/octave/function/polyval.html), [`polyvalm`](https://octave.sourceforge.io/octave/function/polyvalm.html).

- [x] **Finding Roots**
  [`roots`](https://octave.sourceforge.io/octave/function/roots.html), [`polyeig`](https://octave.sourceforge.io/octave/function/polyeig.html), [`compan`](https://octave.sourceforge.io/octave/function/compan.html), [`mpoles`](https://octave.sourceforge.io/octave/function/mpoles.html).
  _`polyeig` uses the dynamic backend._

- [x] **Products of Polynomials**
  [`conv`](https://octave.sourceforge.io/octave/function/conv.html), [`convn`](https://octave.sourceforge.io/octave/function/convn.html), [`deconv`](https://octave.sourceforge.io/octave/function/deconv.html), [`conv2`](https://octave.sourceforge.io/octave/function/conv2.html),
  [`polygcd`](https://octave.sourceforge.io/octave/function/polygcd.html), [`residue`](https://octave.sourceforge.io/octave/function/residue.html).

- [x] **Derivatives / Integrals / Transforms**
  [`polyder`](https://octave.sourceforge.io/octave/function/polyder.html), [`polyint`](https://octave.sourceforge.io/octave/function/polyint.html), [`polyaffine`](https://octave.sourceforge.io/octave/function/polyaffine.html).

- [ ] **Polynomial Interpolation**
  [`polyfit`](https://octave.sourceforge.io/octave/function/polyfit.html), [`splinefit`](https://octave.sourceforge.io/octave/function/splinefit.html), [`padecoef`](https://octave.sourceforge.io/octave/function/padecoef.html), [`mkpp`](https://octave.sourceforge.io/octave/function/mkpp.html),
  [`unmkpp`](https://octave.sourceforge.io/octave/function/unmkpp.html), [`ppval`](https://octave.sourceforge.io/octave/function/ppval.html), [`ppder`](https://octave.sourceforge.io/octave/function/ppder.html), [`ppint`](https://octave.sourceforge.io/octave/function/ppint.html),
  [`ppjumps`](https://octave.sourceforge.io/octave/function/ppjumps.html).
  _Remaining: `splinefit` robust and constrained fits (M)._

- [x] **Miscellaneous Functions**
  [`poly`](https://octave.sourceforge.io/octave/function/poly.html), [`polyout`](https://octave.sourceforge.io/octave/function/polyout.html), [`polyreduce`](https://octave.sourceforge.io/octave/function/polyreduce.html).

- [x] **One-dimensional Interpolation**
  [`interp1`](https://octave.sourceforge.io/octave/function/interp1.html), [`interpft`](https://octave.sourceforge.io/octave/function/interpft.html), [`spline`](https://octave.sourceforge.io/octave/function/spline.html).

- [ ] **Multi-dimensional Interpolation**
  [`interp2`](https://octave.sourceforge.io/octave/function/interp2.html), [`interp3`](https://octave.sourceforge.io/octave/function/interp3.html), [`interpn`](https://octave.sourceforge.io/octave/function/interpn.html).
  _Remaining: `interp3`, `interpn` (L, need N-D arrays)._

- [ ] **Delaunay Triangulation**
  [`delaunay`](https://octave.sourceforge.io/octave/function/delaunay.html), [`delaunayn`](https://octave.sourceforge.io/octave/function/delaunayn.html), [`triplot`](https://octave.sourceforge.io/octave/function/triplot.html), [`trimesh`](https://octave.sourceforge.io/octave/function/trimesh.html),
  [`trisurf`](https://octave.sourceforge.io/octave/function/trisurf.html), [`tetramesh`](https://octave.sourceforge.io/octave/function/tetramesh.html), [`tsearch`](https://octave.sourceforge.io/octave/function/tsearch.html), [`tsearchn`](https://octave.sourceforge.io/octave/function/tsearchn.html),
  [`dsearch`](https://octave.sourceforge.io/octave/function/dsearch.html), [`dsearchn`](https://octave.sourceforge.io/octave/function/dsearchn.html).
  _Remaining: `triplot` (S-M), `trimesh`, `trisurf`, `tetramesh` (L); `delaunayn`, `tsearchn` and `dsearchn` accept 2-D points only._

- [ ] **Voronoi Diagrams**
  [`voronoi`](https://octave.sourceforge.io/octave/function/voronoi.html), [`voronoin`](https://octave.sourceforge.io/octave/function/voronoin.html), [`polyarea`](https://octave.sourceforge.io/octave/function/polyarea.html), [`rectint`](https://octave.sourceforge.io/octave/function/rectint.html),
  [`inpolygon`](https://octave.sourceforge.io/octave/function/inpolygon.html).
  _Remaining: `voronoin` (L)._

- [x] **Convex Hull**
  [`convhull`](https://octave.sourceforge.io/octave/function/convhull.html), [`convhulln`](https://octave.sourceforge.io/octave/function/convhulln.html).

- [ ] **Interpolation on Scattered Data**
  [`griddata`](https://octave.sourceforge.io/octave/function/griddata.html), [`griddata3`](https://octave.sourceforge.io/octave/function/griddata3.html), [`griddatan`](https://octave.sourceforge.io/octave/function/griddatan.html).
  _Remaining: `griddata3`, `griddatan` (L); `griddata` supports `linear` and `nearest`._

- [ ] **Signal Processing**
  [`fft`](https://octave.sourceforge.io/octave/function/fft.html), [`ifft`](https://octave.sourceforge.io/octave/function/ifft.html), [`fft2`](https://octave.sourceforge.io/octave/function/fft2.html), [`ifft2`](https://octave.sourceforge.io/octave/function/ifft2.html),
  [`fftn`](https://octave.sourceforge.io/octave/function/fftn.html), [`ifftn`](https://octave.sourceforge.io/octave/function/ifftn.html), [`fftw`](https://octave.sourceforge.io/octave/function/fftw.html), [`fftconv`](https://octave.sourceforge.io/octave/function/fftconv.html),
  [`fftfilt`](https://octave.sourceforge.io/octave/function/fftfilt.html), [`filter`](https://octave.sourceforge.io/octave/function/filter.html), [`filter2`](https://octave.sourceforge.io/octave/function/filter2.html), [`freqz`](https://octave.sourceforge.io/octave/function/freqz.html),
  [`freqz_plot`](https://octave.sourceforge.io/octave/function/freqz_plot.html), [`sinc`](https://octave.sourceforge.io/octave/function/sinc.html), [`unwrap`](https://octave.sourceforge.io/octave/function/unwrap.html), [`arch_fit`](https://octave.sourceforge.io/octave/function/arch_fit.html),
  [`arch_rnd`](https://octave.sourceforge.io/octave/function/arch_rnd.html), [`arch_test`](https://octave.sourceforge.io/octave/function/arch_test.html), [`arma_rnd`](https://octave.sourceforge.io/octave/function/arma_rnd.html), [`autoreg_matrix`](https://octave.sourceforge.io/octave/function/autoreg_matrix.html),
  [`bartlett`](https://octave.sourceforge.io/octave/function/bartlett.html), [`blackman`](https://octave.sourceforge.io/octave/function/blackman.html), [`detrend`](https://octave.sourceforge.io/octave/function/detrend.html), [`diffpara`](https://octave.sourceforge.io/octave/function/diffpara.html),
  [`durbinlevinson`](https://octave.sourceforge.io/octave/function/durbinlevinson.html), [`fftshift`](https://octave.sourceforge.io/octave/function/fftshift.html), [`ifftshift`](https://octave.sourceforge.io/octave/function/ifftshift.html), [`fractdiff`](https://octave.sourceforge.io/octave/function/fractdiff.html),
  [`hamming`](https://octave.sourceforge.io/octave/function/hamming.html), [`hanning`](https://octave.sourceforge.io/octave/function/hanning.html), [`hurst`](https://octave.sourceforge.io/octave/function/hurst.html), [`pchip`](https://octave.sourceforge.io/octave/function/pchip.html),
  [`periodogram`](https://octave.sourceforge.io/octave/function/periodogram.html), [`sinetone`](https://octave.sourceforge.io/octave/function/sinetone.html), [`sinewave`](https://octave.sourceforge.io/octave/function/sinewave.html), [`spectral_adf`](https://octave.sourceforge.io/octave/function/spectral_adf.html),
  [`spectral_xdf`](https://octave.sourceforge.io/octave/function/spectral_xdf.html), [`spencer`](https://octave.sourceforge.io/octave/function/spencer.html), [`stft`](https://octave.sourceforge.io/octave/function/stft.html), [`synthesis`](https://octave.sourceforge.io/octave/function/synthesis.html),
  [`yulewalker`](https://octave.sourceforge.io/octave/function/yulewalker.html).
  _Remaining: `arch_rnd`, `diffpara`, `fftw` (S), `freqz_plot` (S-M); `fftn` and `ifftn` are 2-D only._
