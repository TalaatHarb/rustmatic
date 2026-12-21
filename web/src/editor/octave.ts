// Octave/MATLAB stream language for CodeMirror, ported from rustmatic-editor's highlight.rs:
// keywords, constants, common builtins, strings vs. transpose quotes, numbers (hex,
// exponents, imaginary units), `...` continuations and `%{ ... %}` block comments.
import { HighlightStyle, StreamLanguage, type StringStream } from '@codemirror/language';
import { tags } from '@lezer/highlight';

const KEYWORDS = new Set(
  (
    'if elseif else end endif while endwhile for endfor do until switch case otherwise endswitch function ' +
    'endfunction return break continue try catch end_try_catch unwind_protect unwind_protect_cleanup ' +
    'end_unwind_protect global persistent parfor endparfor'
  ).split(' '),
);

const CONSTANTS = new Set('pi e Inf inf NaN nan NA eps true false realmax realmin intmax intmin i j'.split(' '));

const BUILTINS = new Set(
  (
    'abs acos acosh acot all angle any asin asinh atan atan2 atanh axis bar cat ceil cell cellfun chol circshift clc ' +
    'clear close columns conj conv cos cosh cov cross cummax cummin cumprod cumsum deconv det diag diff disp display ' +
    'dlmread dlmwrite dot double eig error exist exit exp expm1 eye factorial fclose feof fft fft2 fftshift fgetl ' +
    'fieldnames figure filter find fix fliplr flipud floor fopen fprintf fzero gamma gcd grid hist hold horzcat hypot ' +
    'ifft ifftshift imag input interp1 intersect inv isempty isequal isfield isnan isinf isnumeric isreal isscalar ' +
    'ischar isvector kron lcm legend length linspace load log log10 log1p log2 logical logspace lu magic max mean ' +
    'median meshgrid min mod mode nchoosek ndims nnz norm num2str numel ode45 ones pinv plot polyfit polyval power ' +
    'primes print printf prod qr quad rand randi randn randperm rank real rem repmat reshape round rows save ' +
    'semilogx semilogy setdiff sign sin sinh size sort sprintf sqrt std str2num strcat strcmp strrep strsplit ' +
    'strtrim struct subplot sum svd tan tanh tic title toc trace trapz tril triu union unique var vertcat warning ' +
    'xlabel xor ylabel zeros'
  ).split(' '),
);

interface State {
  /** Nesting depth of `%{ ... %}` block comments. */
  block: number;
  /** Whether a quote at the current position would be a transpose operator. */
  transposeOk: boolean;
}

function blockMarker(line: string): 'open' | 'close' | null {
  const t = line.trim();
  if (t === '%{' || t === '#{') return 'open';
  if (t === '%}' || t === '#}') return 'close';
  return null;
}

function number(stream: StringStream): void {
  if (stream.match(/^0[xX][0-9a-fA-F]+/)) return;
  stream.match(/^\d*/);
  // `3.^2` and `x.'` keep the dot as part of the operator.
  if (stream.peek() === '.' && !/^\.[*/\\^'.]/.test(stream.string.slice(stream.pos))) {
    stream.next();
    stream.match(/^\d*/);
  }
  stream.match(/^[eEdD][+-]?\d+/);
  stream.match(/^[iIjJ](?![A-Za-z0-9_])/);
}

function token(stream: StringStream, state: State): string | null {
  if (stream.sol()) {
    const marker = blockMarker(stream.string);
    if (marker === 'open' || (marker === 'close' && state.block > 0)) {
      state.block += marker === 'open' ? 1 : -1;
      stream.skipToEnd();
      return 'comment';
    }
    if (state.block > 0) {
      stream.skipToEnd();
      return 'comment';
    }
  }
  if (stream.eatSpace()) {
    state.transposeOk = false;
    return null;
  }
  const prevIdent = stream.pos > 0 && /[A-Za-z0-9_]/.test(stream.string[stream.pos - 1]);
  const ch = stream.peek() ?? '';
  const transposeOk = state.transposeOk;
  state.transposeOk = false;

  if (ch === '%' || ch === '#') {
    stream.skipToEnd();
    return 'comment';
  }
  if (stream.match('...')) {
    stream.skipToEnd();
    return 'comment';
  }
  if (ch === '"') {
    stream.next();
    for (let c = stream.next(); c != null; c = stream.next()) {
      if (c === '\\') stream.next();
      else if (c === '"') {
        if (stream.peek() === '"') stream.next();
        else break;
      }
    }
    return 'string';
  }
  if (ch === "'") {
    stream.next();
    if (transposeOk) {
      state.transposeOk = true;
      return 'operator';
    }
    for (let c = stream.next(); c != null; c = stream.next()) {
      if (c === "'") {
        if (stream.peek() === "'") stream.next();
        else break;
      }
    }
    return 'string';
  }
  if (/\d/.test(ch) || (ch === '.' && /\d/.test(stream.string.charAt(stream.pos + 1)) && !prevIdent)) {
    number(stream);
    state.transposeOk = true;
    return 'number';
  }
  if (/[A-Za-z_]/.test(ch)) {
    stream.match(/^[A-Za-z0-9_]+/);
    const word = stream.current();
    state.transposeOk = true;
    // A field access such as `s.end` is not a keyword.
    const field = stream.start > 0 && stream.string[stream.start - 1] === '.';
    if (field) return 'variableName';
    if (KEYWORDS.has(word)) {
      state.transposeOk = word === 'end';
      return 'keyword';
    }
    if (CONSTANTS.has(word)) return 'atom';
    if (BUILTINS.has(word)) return 'builtin';
    return 'variableName';
  }
  stream.next();
  if (')]}'.includes(ch)) {
    state.transposeOk = true;
    return 'bracket';
  }
  if (ch === '.' && stream.peek() === "'") {
    stream.next();
    state.transposeOk = true;
    return 'operator';
  }
  if ('([{'.includes(ch)) return 'bracket';
  if ('+-*/\\^<>=&|~!:,;.@'.includes(ch)) return 'operator';
  return null;
}

export const octaveLanguage = StreamLanguage.define<State>({
  name: 'octave',
  startState: () => ({ block: 0, transposeOk: false }),
  copyState: (s) => ({ ...s }),
  token,
  blankLine: (state) => {
    state.transposeOk = false;
  },
  languageData: { commentTokens: { line: '%', block: { open: '%{', close: '%}' } } },
  tokenTable: { builtin: tags.standard(tags.variableName) },
});

/** Theme-independent highlighting: tokens get classes coloured by CSS variables. */
export const codeHighlightStyle = HighlightStyle.define([
  { tag: [tags.keyword, tags.controlKeyword, tags.definitionKeyword, tags.modifier, tags.self], class: 'syn-keyword' },
  { tag: tags.standard(tags.variableName), class: 'syn-builtin' },
  { tag: [tags.atom, tags.bool, tags.null, tags.constant(tags.variableName)], class: 'syn-constant' },
  { tag: [tags.comment, tags.lineComment, tags.blockComment, tags.docComment], class: 'syn-comment' },
  { tag: [tags.string, tags.character, tags.special(tags.string)], class: 'syn-string' },
  { tag: [tags.number, tags.integer, tags.float], class: 'syn-number' },
  { tag: [tags.operator, tags.punctuation], class: 'syn-operator' },
  { tag: [tags.typeName, tags.className, tags.namespace], class: 'syn-type' },
  { tag: [tags.macroName, tags.attributeName, tags.meta], class: 'syn-macro' },
]);
