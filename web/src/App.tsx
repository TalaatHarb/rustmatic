import { useCallback, useEffect, useMemo, useRef, useState, type ComponentProps, type ReactNode } from 'react';
import { Group, Panel, Separator } from 'react-resizable-panels';
import {
  AlertTriangle,
  Code2,
  FolderTree,
  Image,
  Loader2,
  Moon,
  Play,
  RefreshCw,
  RotateCcw,
  Save,
  Square,
  Sun,
  Table2,
  TerminalSquare,
  TextCursorInput,
} from 'lucide-react';
import { Button } from './components/ui/button';
import { ConsolePane, type ConsoleEntry, type ConsoleKind } from './components/ConsolePane';
import { EditorArea } from './components/EditorArea';
import { FileExplorer } from './components/FileExplorer';
import { FiguresPane, type FigureItem } from './components/FiguresPane';
import { TranspileDialog, type TranspileState } from './components/TranspileDialog';
import { InputDialog } from './components/InputDialog';
import { completionNames } from './editor/completion';
import { WorkspacePane } from './components/WorkspacePane';
import { useDialogs } from './components/dialogs-context';
import { cn, download } from './lib/utils';
import { useMediaQuery } from './lib/useMediaQuery';
import { useVirtualKeyboard } from './lib/useVirtualKeyboard';
import { OverflowMenu, OverflowMenuItem } from './components/OverflowMenu';
import { PwaToast } from './components/PwaToast';
import { DEFAULT_MAIN, defaultProject } from './project/defaults';
import { loadProject, loadSession, saveProject, saveSession } from './project/storage';
import {
  applyFileChanges,
  basename,
  createFile,
  createFolder,
  deleteEntry,
  isUnder,
  joinPath,
  normalizePath,
  projectFunctions,
  renameEntry,
  writeFile,
  type Project,
} from './project/vfs';
import { decodeText, filesFromZip, projectToZip, rustProjectToZip } from './project/zip';
import { workspaceVars, type Metadata, type WorkspaceVar } from './wasm/bridge';
import { RustmaticClient, type EngineStatus } from './wasm/client';
import type { RunChanges } from './wasm/protocol';

const CONSOLE_CAP = 4000;
const FIGURE_CAP = 30;
let nextId = 1;

type MobileTab = 'files' | 'editor' | 'console' | 'workspace' | 'figures';

function errorText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

export default function App() {
  const dialogs = useDialogs();
  // Panels need room: phones (also in landscape) and touch tablets in portrait get the tabbed layout.
  const isDesktop = useMediaQuery('(min-width: 768px) and (min-height: 500px) and ((pointer: fine) or (min-width: 1000px))');
  const keyboardHeight = useVirtualKeyboard(!isDesktop);

  const [project, setProject] = useState<Project | null>(null);
  const [tabs, setTabs] = useState<string[]>([]);
  const [active, setActive] = useState<string | null>(null);
  const [buffers, setBuffers] = useState<Record<string, string>>({});
  const [entries, setEntries] = useState<ConsoleEntry[]>([]);
  const [vars, setVars] = useState<WorkspaceVar[]>([]);
  const [figures, setFigures] = useState<FigureItem[]>([]);
  const [engine, setEngine] = useState<{ status: EngineStatus; message?: string }>({ status: 'loading' });
  const [running, setRunning] = useState(false);
  const [transpiled, setTranspiled] = useState<TranspileState | null>(null);
  const [dark, setDark] = useState(() => document.documentElement.classList.contains('dark'));
  const [mobileTab, setMobileTab] = useState<MobileTab>('editor');
  const [metadata, setMetadata] = useState<Metadata | null>(null);
  const [inputRequest, setInputRequest] = useState<{ id: number; output: string } | null>(null);
  const completions = useMemo(() => completionNames(metadata?.completions ?? [], vars.map((v) => v.name), Object.values({ ...project?.files, ...buffers })), [metadata, vars, project, buffers]);

  const client = useRef<RustmaticClient | null>(null);
  const runningRef = useRef(false);
  const editorApi = useRef<{ getSelection(): string } | null>(null);

  // ---------- console ----------

  const append = useCallback((kind: ConsoleKind, text: string, line = true) => {
    if (!text) return;
    setEntries((prev) => {
      const last = prev[prev.length - 1];
      const sep = line && last && !last.text.endsWith('\n') ? '\n' : '';
      const next = [...prev, { id: nextId++, kind, text: sep + text + (line && !text.endsWith('\n') ? '\n' : '') }];
      return next.length > CONSOLE_CAP ? next.slice(next.length - CONSOLE_CAP) : next;
    });
  }, []);

  // ---------- engine ----------

  useEffect(() => {
    const c = new RustmaticClient({
      onStatus: (status, message) => setEngine({ status, message }),
      onStream: (stream, text) =>
        append(stream === 'stdout' ? 'output' : /^\s*warning/i.test(text) ? 'warning' : 'error', text, false),
      onMetadata: (info) => {
        setMetadata(info);
        append('info', `rustmatic ${info.version} — interpreter ready`);
      },
      onInput: (output) => setInputRequest({ id: nextId++, output }),
      onInputCleared: () => setInputRequest(null),
    });
    client.current = c;
    return () => c.dispose();
  }, [append]);

  // ---------- load & persist ----------

  useEffect(() => {
    let cancelled = false;
    (async () => {
      const [{ project: p, fresh }, session] = await Promise.all([loadProject(), loadSession()]);
      if (cancelled) return;
      const openTabs = fresh || !session ? [DEFAULT_MAIN].filter((t) => t in p.files) : session.tabs.filter((t) => t in p.files);
      const bufs: Record<string, string> = {};
      for (const t of openTabs) bufs[t] = session?.buffers[t] ?? p.files[t];
      setProject(p);
      setTabs(openTabs);
      setBuffers(bufs);
      setActive(session?.active && openTabs.includes(session.active) ? session.active : (openTabs[0] ?? null));
      append('info', 'rustmatic web — Ctrl+Enter/F5 runs the file, Ctrl+Shift+Enter/F9 runs the selection, Ctrl+S saves.');
    })();
    return () => {
      cancelled = true;
    };
  }, [append]);

  useEffect(() => {
    if (!project) return;
    const t = setTimeout(() => saveProject(project), 300);
    return () => clearTimeout(t);
  }, [project]);

  const dirty = useMemo(() => new Set(tabs.filter((t) => project && buffers[t] !== project.files[t])), [tabs, buffers, project]);

  useEffect(() => {
    if (!project) return;
    const t = setTimeout(() => {
      const unsaved: Record<string, string> = {};
      for (const p of dirty) unsaved[p] = buffers[p];
      saveSession({ tabs, active, buffers: unsaved });
    }, 500);
    return () => clearTimeout(t);
  }, [tabs, active, buffers, dirty, project]);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark);
    localStorage.setItem('rustmatic.theme', dark ? 'dark' : 'light');
    // The browser UI follows the app theme, which may differ from the system one.
    for (const m of document.querySelectorAll('meta[name="theme-color"]')) m.setAttribute('content', dark ? '#111418' : '#fcfcfc');
  }, [dark]);

  // ---------- running ----------

  /** The project as the interpreter should see it: saved files overlaid with open buffers. */
  const currentFiles = (): Record<string, string> => ({ ...(project?.files ?? {}), ...buffers });

  const addFigures = (items: { name: string; svg: string }[]) => {
    if (items.length === 0) return;
    setFigures((f) => [...items.map((x) => ({ id: nextId++, ...x })).reverse(), ...f].slice(0, FIGURE_CAP));
  };

  const applyChanges = (changes: RunChanges | undefined) => {
    if (!changes || !project) return;
    const { written, deleted, skipped } = changes;
    const paths = Object.keys(written);
    if (paths.length || deleted.length) {
      const before = project.files;
      setProject((p) => (p ? applyFileChanges(p, { written, deleted }) : p));
      setBuffers((b) => {
        const n = { ...b };
        for (const path of paths) if (path in n && n[path] === before[path]) n[path] = written[path];
        return n;
      });
      const gone = deleted.filter((d) => tabs.includes(d) && buffers[d] === before[d]);
      if (gone.length) closeTabs(gone);
      if (paths.length) append('info', `files written: ${paths.join(', ')}`);
      if (deleted.length) append('info', `files deleted: ${deleted.join(', ')}`);
      addFigures(paths.filter((p) => p.endsWith('.svg')).map((p) => ({ name: basename(p), svg: written[p] })));
    }
    if (skipped.length) append('warning', `binary files are not kept in the project: ${skipped.join(', ')}`);
  };

  const canRun = engine.status === 'ready' && !running && project !== null;

  const run = async (source: string, echo: string) => {
    const c = client.current;
    if (!c || runningRef.current || engine.status !== 'ready') return;
    runningRef.current = true;
    setRunning(true);
    append('input', `>> ${echo}`);
    const outcome = await c.exec(source, currentFiles());
    runningRef.current = false;
    setRunning(false);
    if (outcome.kind === 'stopped') return;
    if (outcome.kind === 'crashed') {
      append('error', `interpreter crashed (${outcome.message}); the session was reset`);
      setVars([]);
      applyChanges(outcome.changes);
      return;
    }
    const r = outcome.result;
    if (r.clearConsole) setEntries([{ id: nextId++, kind: 'input', text: `>> ${echo}\n` }]);
    append('output', r.output.replace(/\n$/, ''));
    if (r.error) append('error', `error: ${r.error}`);
    for (const f of r.figures) append('info', `figure: ${f.name}`);
    addFigures(r.figures);
    setVars(workspaceVars(r));
    applyChanges(outcome.changes);
    if (r.exitRequested) {
      await c.reset();
      setVars([]);
      append('info', 'exit requested: the session was reset');
    }
    if (!isDesktop && r.figures.length) setMobileTab('figures');
  };

  const mainSource = (path: string) => {
    const files = currentFiles();
    return projectFunctions(files, path) + files[path];
  };

  const runFile = () => {
    if (!active) return;
    if (!active.endsWith('.m')) {
      append('warning', `${active} is not an .m script`);
      return;
    }
    if (!isDesktop) setMobileTab('console');
    run(mainSource(active), `run ${active}`);
  };

  const runSelection = (code: string) => {
    if (!code.trim()) return;
    const lines = code.split('\n');
    if (!isDesktop) setMobileTab('console');
    run(code, lines.length > 1 ? `${lines[0]} …(${lines.length} lines)` : code);
  };

  const stop = () => {
    client.current?.restart();
    runningRef.current = false;
    setRunning(false);
    setVars([]);
    append('warning', 'Execution stopped. The interpreter was restarted, so all variables were cleared.');
  };

  const resetSession = async () => {
    if (!client.current || running) return;
    await client.current.reset();
    setVars([]);
    append('info', 'session reset: variables and functions cleared');
  };

  const transpile = async () => {
    if (!active || !client.current || !canRun) return;
    const path = active;
    const files = currentFiles();
    const source = projectFunctions(files, path) + files[path];
    setTranspiled({ path, loading: true, rust: null, error: null });
    const [outcome, cargo] = await Promise.all([client.current.transpile(source), client.current.transpileProject(source)]);
    if (outcome.kind === 'ok') {
      let projectZip: Uint8Array | undefined;
      let projectError = cargo.kind === 'ok' ? cargo.result.error : cargo.kind === 'crashed' ? cargo.message : 'stopped';
      if (cargo.kind === 'ok' && cargo.result.files) {
        try { projectZip = rustProjectToZip(cargo.result.files, files); }
        catch (e) { projectError = errorText(e); }
      }
      setTranspiled({ path, loading: false, ...outcome.result, projectZip, projectError });
    }
    else setTranspiled({ path, loading: false, rust: null, error: outcome.kind === 'stopped' ? 'stopped' : `interpreter crashed: ${outcome.message}` });
  };

  // ---------- files ----------

  const openFile = (path: string) => {
    if (!project || !(path in project.files)) return;
    setTabs((t) => (t.includes(path) ? t : [...t, path]));
    setBuffers((b) => (path in b ? b : { ...b, [path]: project.files[path] }));
    setActive(path);
    if (!isDesktop) setMobileTab('editor');
  };

  function closeTabs(paths: string[]) {
    const remaining = tabs.filter((p) => !paths.includes(p));
    if (!active || paths.includes(active)) {
      const i = active ? tabs.indexOf(active) : 0;
      setActive(remaining[Math.min(i, remaining.length - 1)] ?? null);
    }
    setTabs(remaining);
    setBuffers((b) => Object.fromEntries(Object.entries(b).filter(([p]) => !paths.includes(p))));
  }

  const closeTab = async (path: string) => {
    if (dirty.has(path) && !(await dialogs.confirm('Unsaved changes', `Close ${path} and discard its unsaved changes?`, 'Discard'))) return;
    closeTabs([path]);
  };

  const save = () => {
    if (!active || !project) return;
    setProject(writeFile(project, active, buffers[active] ?? ''));
  };

  const tryProject = (f: () => void) => {
    try {
      f();
    } catch (e) {
      append('error', errorText(e));
    }
  };

  const newFile = async (dir: string) => {
    const name = await dialogs.prompt('New file', `File name${dir ? ` in ${dir}/` : ''}`, 'untitled.m');
    if (!name || !project) return;
    tryProject(() => {
      const path = normalizePath(joinPath(dir, name));
      setProject(createFile(project, path, path.endsWith('.m') ? `% ${basename(path)}\n` : ''));
      setTabs((t) => [...t, path]);
      setBuffers((b) => ({ ...b, [path]: path.endsWith('.m') ? `% ${basename(path)}\n` : '' }));
      setActive(path);
      if (!isDesktop) setMobileTab('editor');
    });
  };

  const newFolder = async (dir: string) => {
    const name = await dialogs.prompt('New folder', `Folder name${dir ? ` in ${dir}/` : ''}`, 'folder');
    if (!name || !project) return;
    tryProject(() => setProject(createFolder(project, joinPath(dir, name))));
  };

  const rename = async (path: string) => {
    const to = await dialogs.prompt('Rename / move', 'New path', path);
    if (!to || !project) return;
    tryProject(() => {
      const { project: p, moved } = renameEntry(project, path, to);
      setProject(p);
      const remap = (x: string) => moved.get(x) ?? x;
      setTabs((t) => t.map(remap));
      setActive((a) => (a ? remap(a) : a));
      setBuffers((b) => Object.fromEntries(Object.entries(b).map(([k, v]) => [remap(k), v])));
    });
  };

  const remove = async (path: string) => {
    if (!project) return;
    const isFile = path in project.files;
    if (!(await dialogs.confirm('Delete', `Delete ${isFile ? 'file' : 'folder'} ${path}${isFile ? '' : ' and everything in it'}?`, 'Delete'))) return;
    setProject(deleteEntry(project, path));
    closeTabs(tabs.filter((t) => isUnder(t, path)));
  };

  const importFiles = async (list: FileList) => {
    if (!project) return;
    const files: Record<string, string> = {};
    const folders: string[] = [];
    const skipped: string[] = [];
    for (const file of Array.from(list)) {
      const rel = file.webkitRelativePath || file.name;
      const bytes = new Uint8Array(await file.arrayBuffer());
      if (/\.zip$/i.test(file.name)) {
        try {
          const z = filesFromZip(bytes);
          Object.assign(files, z.files);
          folders.push(...z.folders);
          skipped.push(...z.skipped);
        } catch (e) {
          append('error', `${file.name}: ${errorText(e)}`);
        }
        continue;
      }
      const text = decodeText(bytes);
      try {
        if (text === null) skipped.push(rel);
        else files[normalizePath(rel)] = text;
      } catch {
        skipped.push(rel);
      }
    }
    const paths = Object.keys(files);
    const conflicts = paths.filter((p) => p in project.files);
    if (conflicts.length && !(await dialogs.confirm('Overwrite files?', `These files already exist and will be replaced:\n${conflicts.join('\n')}`, 'Overwrite'))) return;
    setProject({ files: { ...project.files, ...files }, folders: [...new Set([...project.folders, ...folders])] });
    setBuffers((b) => {
      const n = { ...b };
      for (const p of paths) if (p in n) n[p] = files[p];
      return n;
    });
    if (paths.length) append('info', `imported ${paths.length} file(s): ${paths.join(', ')}`);
    if (skipped.length) append('warning', `skipped binary files: ${skipped.join(', ')}`);
  };

  const exportZip = () => {
    if (!project) return;
    download('rustmatic-project.zip', projectToZip({ ...project, files: currentFiles() }) as BlobPart, 'application/zip');
  };

  const resetProject = async () => {
    if (!(await dialogs.confirm('Restore examples', 'Replace all project files with the example project? This cannot be undone.', 'Replace'))) return;
    const p = defaultProject();
    setProject(p);
    setTabs([DEFAULT_MAIN]);
    setBuffers({ [DEFAULT_MAIN]: p.files[DEFAULT_MAIN] });
    setActive(DEFAULT_MAIN);
  };

  // Shortcuts that also work outside the editor (the editor handles its own first).
  const shortcuts = useRef({ runFile, save });
  useEffect(() => {
    shortcuts.current = { runFile, save };
  });
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented) return;
      if (e.key === 'F5' || ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && !(e.target instanceof HTMLInputElement))) {
        e.preventDefault();
        shortcuts.current.runFile();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
        e.preventDefault();
        shortcuts.current.save();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  // ---------- layout ----------

  if (!project) {
    return (
      <div className="flex h-full items-center justify-center gap-2 text-sm text-muted-foreground">
        <Loader2 className="size-4 animate-spin" /> Loading project…
      </div>
    );
  }

  const explorer = (
    <FileExplorer
      project={project}
      activePath={active}
      dirty={dirty}
      onOpen={openFile}
      onCreateFile={newFile}
      onCreateFolder={newFolder}
      onRename={rename}
      onDelete={remove}
      onDownload={(p) => download(basename(p), buffers[p] ?? project.files[p])}
      onImport={importFiles}
      onExportZip={exportZip}
      onResetProject={resetProject}
    />
  );
  const editor = (
    <EditorArea
      tabs={tabs}
      active={active}
      buffers={buffers}
      dirty={dirty}
      onActivate={setActive}
      onCloseTab={closeTab}
      onReady={(api) => (editorApi.current = api)}
      onChange={(path, text) => setBuffers((b) => (b[path] === text ? b : { ...b, [path]: text }))}
      onSave={save}
      onRun={runFile}
      onRunSelection={runSelection}
      completions={completions}
    />
  );
  const consolePane = (
    <ConsolePane entries={entries} running={running} canRun={canRun} onCommand={(cmd) => run(cmd, cmd)} onClear={() => setEntries([])} completions={completions} />
  );
  const workspace = <WorkspacePane vars={vars} />;
  const figuresPane = (
    <FiguresPane figures={figures} onRemove={(id) => setFigures((f) => f.filter((x) => x.id !== id))} onClear={() => setFigures([])} />
  );

  const handle = (vertical = false) => (
    <Separator className={cn('resize-handle', vertical ? 'h-1' : 'w-1')} />
  );

  const runSelectionNow = () => editorApi.current && runSelection(editorApi.current.getSelection());
  const toggleTheme = () => setDark((d) => !d);

  return (
    <div
      className="flex h-dvh flex-col pr-[env(safe-area-inset-right)] pl-[env(safe-area-inset-left)]"
      style={keyboardHeight ? { height: keyboardHeight } : undefined}
    >
      <header className="box-content flex h-11 shrink-0 pointer-coarse:h-12 items-center gap-1 border-b border-border px-2 pt-[env(safe-area-inset-top)]">
        <div className="mr-2 flex items-center gap-1.5 font-semibold">
          <span className="grid size-6 place-items-center rounded bg-primary font-mono text-xs text-primary-foreground">rm</span>
          <span className="hidden sm:inline">rustmatic</span>
          {metadata && <span className="text-xs text-muted-foreground" aria-label={`Version ${metadata.version}`}>{metadata.version}</span>}
        </div>
        <ToolButton label="Run" hint="Ctrl+Enter / F5" variant="primary" disabled={!canRun || !active} onClick={runFile}>
          <Play />
        </ToolButton>
        {isDesktop && (
          <ToolButton label="Run selection" hint="Ctrl+Shift+Enter / F9" disabled={!canRun || !active} onClick={runSelectionNow}>
            <TextCursorInput />
          </ToolButton>
        )}
        <ToolButton label="Stop" hint="terminates the interpreter (clears variables)" variant={running ? 'destructive' : 'ghost'} disabled={!running} onClick={stop}>
          <Square />
        </ToolButton>
        <ToolButton label="Save" hint="Ctrl+S" disabled={!active || !dirty.has(active)} onClick={save}>
          <Save />
        </ToolButton>
        {isDesktop && (
          <>
            <ToolButton label="Transpile to Rust" disabled={!canRun || !active?.endsWith('.m')} onClick={transpile}>
              <Code2 />
            </ToolButton>
            <ToolButton label="Reset session" hint="clear all variables" disabled={!canRun} onClick={resetSession}>
              <RotateCcw />
            </ToolButton>
          </>
        )}
        <div className="ml-auto flex items-center gap-2">
          <EngineBadge status={engine.status} running={running} />
          {isDesktop ? (
            <Button size="icon" aria-label={dark ? 'Switch to light theme' : 'Switch to dark theme'} title="Toggle theme" onClick={toggleTheme}>
              {dark ? <Sun /> : <Moon />}
            </Button>
          ) : (
            <OverflowMenu label="More actions">
              <OverflowMenuItem icon={<TextCursorInput />} disabled={!canRun || !active} onSelect={runSelectionNow}>
                Run selection
              </OverflowMenuItem>
              <OverflowMenuItem icon={<Code2 />} disabled={!canRun || !active?.endsWith('.m')} onSelect={transpile}>
                Transpile to Rust
              </OverflowMenuItem>
              <OverflowMenuItem icon={<RotateCcw />} disabled={!canRun} onSelect={resetSession}>
                Reset session
              </OverflowMenuItem>
              <OverflowMenuItem icon={dark ? <Sun /> : <Moon />} onSelect={toggleTheme}>
                {dark ? 'Light theme' : 'Dark theme'}
              </OverflowMenuItem>
            </OverflowMenu>
          )}
        </div>
      </header>

      {engine.status === 'error' && (
        <div role="alert" className="flex shrink-0 items-start gap-2 border-b border-destructive/40 bg-destructive/10 px-3 py-2 text-sm">
          <AlertTriangle className="mt-0.5 size-4 shrink-0 text-destructive" />
          <div className="min-w-0 flex-1">
            <p className="font-medium">Could not load the interpreter (rustmatic.wasm).</p>
            <p className="text-muted-foreground">
              {engine.message} — when developing locally, build it with <code className="rounded bg-muted px-1">npm run build:wasm</code> and reload.
            </p>
          </div>
          <Button size="sm" variant="outline" onClick={() => client.current?.restart()}>
            <RefreshCw /> Retry
          </Button>
        </div>
      )}

      {isDesktop ? (
        <Group orientation="horizontal" className="min-h-0 flex-1">
          <Panel id="explorer" defaultSize="18%" minSize="10%" collapsible>
            {explorer}
          </Panel>
          {handle()}
          <Panel id="center" defaultSize="52%" minSize="25%">
            <Group orientation="vertical">
              <Panel id="editor" defaultSize="62%" minSize="15%">
                {editor}
              </Panel>
              {handle(true)}
              <Panel id="console" defaultSize="38%" minSize="10%">
                {consolePane}
              </Panel>
            </Group>
          </Panel>
          {handle()}
          <Panel id="side" defaultSize="30%" minSize="12%" collapsible>
            <Group orientation="vertical">
              <Panel id="workspace" defaultSize="45%" minSize="10%">
                {workspace}
              </Panel>
              {handle(true)}
              <Panel id="figures" defaultSize="55%" minSize="10%">
                {figuresPane}
              </Panel>
            </Group>
          </Panel>
        </Group>
      ) : (
        <>
          <main className="relative min-h-0 flex-1">
            {(
              [
                ['files', explorer],
                ['editor', editor],
                ['console', consolePane],
                ['workspace', workspace],
                ['figures', figuresPane],
              ] as [MobileTab, ReactNode][]
            ).map(([id, node]) => (
              <div key={id} id={`panel-${id}`} role="tabpanel" aria-labelledby={`tab-${id}`} className={cn('absolute inset-0', mobileTab !== id && 'hidden')}>
                {node}
              </div>
            ))}
          </main>
          <nav role="tablist" aria-label="Panes" hidden={keyboardHeight !== null} className="grid shrink-0 grid-cols-5 border-t border-border bg-panel pb-[env(safe-area-inset-bottom)]">
            {(
              [
                ['files', 'Files', FolderTree],
                ['editor', 'Editor', Code2],
                ['console', 'Console', TerminalSquare],
                ['workspace', 'Variables', Table2],
                ['figures', 'Figures', Image],
              ] as const
            ).map(([id, label, Icon]) => (
              <button
                key={id}
                id={`tab-${id}`}
                type="button"
                role="tab"
                aria-selected={mobileTab === id}
                onClick={() => setMobileTab(id)}
                className={cn(
                  'relative flex min-h-13 flex-col items-center justify-center gap-0.5 py-1.5 text-[11px]',
                  mobileTab === id ? 'text-primary after:absolute after:inset-x-3 after:top-0 after:border-t-2 after:border-primary' : 'text-muted-foreground',
                )}
              >
                <Icon className="size-5" />
                {label}
                {id === 'figures' && figures.length > 0 && <span className="absolute top-1 right-[calc(50%-1.25rem)] size-1.5 rounded-full bg-primary" />}
              </button>
            ))}
          </nav>
        </>
      )}

      <TranspileDialog state={transpiled} onClose={() => setTranspiled(null)} />
      {inputRequest && <InputDialog key={inputRequest.id} output={inputRequest.output} onReply={(value) => client.current?.replyInput(value)} onStop={stop} />}
      <PwaToast className={isDesktop ? 'right-4 bottom-4' : 'bottom-[calc(4rem+env(safe-area-inset-bottom))] left-1/2 w-max -translate-x-1/2'} />
    </div>
  );
}

function ToolButton({
  label,
  hint,
  children,
  ...props
}: { label: string; hint?: string; children: ReactNode } & ComponentProps<typeof Button>) {
  return (
    <Button size="sm" title={hint ? `${label} (${hint})` : label} aria-label={label} className="h-8 px-2" {...props}>
      {children}
      <span className="hidden lg:inline">{label}</span>
    </Button>
  );
}

function EngineBadge({ status, running }: { status: EngineStatus; running: boolean }) {
  const [text, cls] =
    status === 'loading'
      ? ['Loading interpreter…', 'text-muted-foreground']
      : status === 'error'
        ? ['Interpreter unavailable', 'text-destructive']
        : running
          ? ['Running…', 'text-primary']
          : ['Ready', 'text-muted-foreground'];
  return (
    <span className={cn('flex items-center gap-1.5 text-xs', cls)} role="status">
      {status === 'loading' || running ? (
        <Loader2 className="size-3.5 animate-spin" />
      ) : (
        <span className={cn('size-2 rounded-full', status === 'error' ? 'bg-destructive' : 'bg-green-500')} />
      )}
      <span className="hidden sm:inline">{text}</span>
    </span>
  );
}
