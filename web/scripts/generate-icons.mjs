// Generates the app icons in public/ from one vector definition: the orange rounded square with
// "rm" drawn as strokes (no font dependency, so every renderer draws the same glyphs).
//
//   npm install --no-save sharp && node scripts/generate-icons.mjs
//
// The PNGs are committed, so this only needs to run when the design changes.
import { writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ORANGE = '#c2410c';
const pub = resolve(dirname(fileURLToPath(import.meta.url)), '../public');

const glyphs = `<g fill="none" stroke="#fff" stroke-width="40" stroke-linecap="round" stroke-linejoin="round" transform="translate(-42 -12)">
    <path d="M168 196V340M168 244C168 212 188 196 228 196"/>
    <path d="M276 196V340M276 236C276 210 290 196 314 196S352 210 352 236V340M352 236C352 210 366 196 390 196S428 210 428 236V340"/>
  </g>`;

/** `rounded`: the favicon look; otherwise a full-bleed square with the glyphs scaled into the safe zone. */
const svg = ({ rounded, scale = 1 }) => `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">
  ${rounded ? `<rect width="512" height="512" rx="104" fill="${ORANGE}"/>` : `<rect width="512" height="512" fill="${ORANGE}"/>`}
  <g transform="translate(256 256) scale(${scale}) translate(-256 -256)">
  ${glyphs}
  </g>
</svg>
`;

const icon = svg({ rounded: true });
writeFileSync(resolve(pub, 'icon.svg'), icon);

let sharp;
try {
  sharp = (await import('sharp')).default;
} catch {
  console.error('generate-icons: wrote icon.svg; install sharp (npm install --no-save sharp) to render the PNGs');
  process.exit(1);
}

const png = (source, size, name) =>
  sharp(Buffer.from(source), { density: (72 * size) / 512 })
    .resize(size, size)
    .png({ compressionLevel: 9 })
    .toFile(resolve(pub, name));

await Promise.all([
  png(icon, 192, 'pwa-192x192.png'),
  png(icon, 512, 'pwa-512x512.png'),
  // Maskable icons must keep their content inside the central 80% circle.
  png(svg({ rounded: false, scale: 0.78 }), 512, 'maskable-icon-512x512.png'),
  // iOS rounds the corners itself and shows transparency as black.
  png(svg({ rounded: false, scale: 0.9 }), 180, 'apple-touch-icon-180x180.png'),
]);
console.log('generate-icons: wrote icon.svg and PNG icons to public/');
