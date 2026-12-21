import { useState } from 'react';
import { Download, Maximize2, Trash2, X } from 'lucide-react';
import { Button } from './ui/button';
import { Dialog } from './ui/dialog';
import { download, svgDataUrl } from '@/lib/utils';

export interface FigureItem {
  id: number;
  name: string;
  svg: string;
}

interface Props {
  figures: FigureItem[];
  onRemove(id: number): void;
  onClear(): void;
}

/** SVG figures are shown through <img> data URLs, so any script inside them never runs. */
export function FiguresPane({ figures, onRemove, onClear }: Props) {
  const [zoom, setZoom] = useState<FigureItem | null>(null);
  return (
    <section className="flex h-full min-h-0 flex-col" aria-label="Figures">
      <div className="flex h-9 shrink-0 pointer-coarse:h-12 items-center border-b border-border bg-panel px-2">
        <h2 className="text-xs font-semibold tracking-wide text-muted-foreground uppercase">Figures</h2>
        <Button size="sm" className="ml-auto" disabled={figures.length === 0} onClick={onClear}>
          <Trash2 /> Clear
        </Button>
      </div>
      <div className="min-h-0 flex-1 overflow-auto p-2">
        {figures.length === 0 ? (
          <p className="p-1 text-sm text-muted-foreground">Plots appear here (plot, bar, hist, print, ...).</p>
        ) : (
          <ul className="grid gap-2 [grid-template-columns:repeat(auto-fill,minmax(14rem,1fr))]">
            {figures.map((f) => (
              <li key={f.id} className="overflow-hidden rounded-md border border-border bg-white">
                <button type="button" className="block w-full cursor-zoom-in" onClick={() => setZoom(f)} aria-label={`Enlarge ${f.name}`}>
                  <img src={svgDataUrl(f.svg)} alt={f.name} className="h-auto w-full" />
                </button>
                <div className="flex items-center gap-0.5 border-t border-border bg-panel px-2 py-0.5 text-foreground">
                  <span className="min-w-0 flex-1 truncate font-mono text-xs" title={f.name}>
                    {f.name}
                  </span>
                  <Button size="icon" className="h-6 w-6" title="Enlarge" aria-label={`Enlarge ${f.name}`} onClick={() => setZoom(f)}>
                    <Maximize2 />
                  </Button>
                  <Button size="icon" className="h-6 w-6" title="Download SVG" aria-label={`Download ${f.name}`} onClick={() => download(f.name, f.svg, 'image/svg+xml')}>
                    <Download />
                  </Button>
                  <Button size="icon" className="h-6 w-6" title="Remove" aria-label={`Remove ${f.name}`} onClick={() => onRemove(f.id)}>
                    <X />
                  </Button>
                </div>
              </li>
            ))}
          </ul>
        )}
      </div>
      <Dialog open={zoom !== null} onClose={() => setZoom(null)} title={zoom?.name ?? ''} className="w-[min(64rem,calc(100vw-2rem))]">
        {zoom && <img src={svgDataUrl(zoom.svg)} alt={zoom.name} className="h-auto w-full rounded bg-white" />}
      </Dialog>
    </section>
  );
}
