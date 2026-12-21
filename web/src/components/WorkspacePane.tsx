import type { WorkspaceVar } from '@/wasm/bridge';

export function WorkspacePane({ vars }: { vars: WorkspaceVar[] }) {
  return (
    <section className="flex h-full min-h-0 flex-col" aria-label="Workspace">
      <div className="flex h-9 shrink-0 pointer-coarse:h-12 items-center border-b border-border bg-panel px-2">
        <h2 className="text-xs font-semibold tracking-wide text-muted-foreground uppercase">Workspace</h2>
        <span className="ml-auto text-xs text-muted-foreground">{vars.length} {vars.length === 1 ? 'variable' : 'variables'}</span>
      </div>
      <div className="min-h-0 flex-1 overflow-auto">
        {vars.length === 0 ? (
          <p className="p-3 text-sm text-muted-foreground">No variables yet. Run a script or a command.</p>
        ) : (
          <table className="w-full border-collapse text-left font-mono text-xs">
            <thead className="sticky top-0 bg-panel text-muted-foreground">
              <tr>
                <th scope="col" className="px-2 py-1 font-medium">Name</th>
                <th scope="col" className="px-2 py-1 font-medium">Size / class</th>
                <th scope="col" className="px-2 py-1 font-medium">Value</th>
              </tr>
            </thead>
            <tbody>
              {vars.map((v) => (
                <tr key={v.name} className="border-t border-border hover:bg-accent">
                  <td className="px-2 py-1 font-semibold whitespace-nowrap">{v.name}</td>
                  <td className="px-2 py-1 whitespace-nowrap text-muted-foreground">{v.size}</td>
                  <td className="max-w-0 truncate px-2 py-1" title={v.preview}>
                    {v.preview}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </section>
  );
}
