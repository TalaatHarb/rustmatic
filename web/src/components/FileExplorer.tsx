import { useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronRight,
  Download,
  FileArchive,
  FileCode2,
  FilePlus2,
  FileText,
  Folder,
  FolderOpen,
  FolderPlus,
  FolderUp,
  Pencil,
  RotateCcw,
  Trash2,
  Upload,
} from 'lucide-react';
import { Button } from './ui/button';
import { cn } from '@/lib/utils';
import { buildTree, dirname, type Project, type TreeNode } from '@/project/vfs';

export interface ExplorerActions {
  onOpen(path: string): void;
  onCreateFile(dir: string): void;
  onCreateFolder(dir: string): void;
  onRename(path: string): void;
  onDelete(path: string): void;
  onDownload(path: string): void;
  onImport(files: FileList): void;
  onExportZip(): void;
  onResetProject(): void;
}

interface Props extends ExplorerActions {
  project: Project;
  activePath: string | null;
  dirty: Set<string>;
}

export function FileExplorer({ project, activePath, dirty, ...actions }: Props) {
  const [collapsed, setCollapsed] = useState<Set<string>>(new Set());
  const [selected, setSelected] = useState<{ path: string; folder: boolean } | null>(null);
  const filesInput = useRef<HTMLInputElement>(null);
  const folderInput = useRef<HTMLInputElement>(null);
  const tree = buildTree(project);

  const targetDir = selected ? (selected.folder ? selected.path : dirname(selected.path)) : '';

  const toggle = (path: string) =>
    setCollapsed((c) => {
      const n = new Set(c);
      if (n.has(path)) n.delete(path);
      else n.add(path);
      return n;
    });

  const row = (node: TreeNode, depth: number) => {
    const isFolder = node.type === 'folder';
    const open = isFolder && !collapsed.has(node.path);
    const active = node.path === activePath;
    const Icon = isFolder ? (open ? FolderOpen : Folder) : node.name.endsWith('.m') ? FileCode2 : FileText;
    return (
      <li key={node.path} role="none">
        <div
          role="treeitem"
          aria-expanded={isFolder ? open : undefined}
          aria-selected={selected?.path === node.path}
          tabIndex={0}
          className={cn(
            'group flex h-7 cursor-pointer items-center gap-1 pr-1 text-sm select-none hover:bg-accent pointer-coarse:h-11',
            active && 'bg-accent font-medium',
            selected?.path === node.path && 'ring-1 ring-ring ring-inset',
          )}
          style={{ paddingLeft: `${depth * 12 + 4}px` }}
          onClick={() => {
            setSelected({ path: node.path, folder: isFolder });
            if (isFolder) toggle(node.path);
            else actions.onOpen(node.path);
          }}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              (e.currentTarget as HTMLElement).click();
            } else if (e.key === 'F2') actions.onRename(node.path);
            else if (e.key === 'Delete') actions.onDelete(node.path);
          }}
        >
          {isFolder ? (
            open ? (
              <ChevronDown className="size-3.5 shrink-0 text-muted-foreground" />
            ) : (
              <ChevronRight className="size-3.5 shrink-0 text-muted-foreground" />
            )
          ) : (
            <span className="w-3.5 shrink-0" />
          )}
          <Icon className={cn('size-4 shrink-0', isFolder ? 'text-primary' : 'text-muted-foreground')} />
          <span className="min-w-0 flex-1 truncate">
            {node.name}
            {dirty.has(node.path) && <span className="ml-1 text-primary" aria-label="unsaved">●</span>}
          </span>
          <span className={cn('hidden shrink-0 group-focus-within:flex group-hover:flex [@media(hover:none)]:@min-[18rem]/explorer:flex', selected?.path === node.path && '[@media(hover:none)]:flex')}>
            {isFolder && (
              <Button size="icon" className="h-6 w-6" title="New file here" aria-label={`New file in ${node.name}`} onClick={(e) => (e.stopPropagation(), actions.onCreateFile(node.path))}>
                <FilePlus2 />
              </Button>
            )}
            {!isFolder && (
              <Button size="icon" className="h-6 w-6" title="Download" aria-label={`Download ${node.name}`} onClick={(e) => (e.stopPropagation(), actions.onDownload(node.path))}>
                <Download />
              </Button>
            )}
            <Button size="icon" className="h-6 w-6" title="Rename (F2)" aria-label={`Rename ${node.name}`} onClick={(e) => (e.stopPropagation(), actions.onRename(node.path))}>
              <Pencil />
            </Button>
            <Button size="icon" className="h-6 w-6 hover:text-destructive" title="Delete" aria-label={`Delete ${node.name}`} onClick={(e) => (e.stopPropagation(), actions.onDelete(node.path))}>
              <Trash2 />
            </Button>
          </span>
        </div>
        {isFolder && open && node.children.length > 0 && <ul role="group">{node.children.map((c) => row(c, depth + 1))}</ul>}
      </li>
    );
  };

  return (
    <section className="@container/explorer flex h-full min-h-0 flex-col bg-panel" aria-label="File explorer">
      <div className="flex h-9 shrink-0 items-center gap-0.5 border-b border-border px-2 pointer-coarse:h-auto pointer-coarse:min-h-12 pointer-coarse:flex-wrap">
        <h2 className="mr-auto text-xs font-semibold tracking-wide text-muted-foreground uppercase pointer-coarse:@max-[20rem]/explorer:basis-full pointer-coarse:@max-[20rem]/explorer:pt-2">Explorer</h2>
        <Button size="icon" title="New file" aria-label="New file" onClick={() => actions.onCreateFile(targetDir)}>
          <FilePlus2 />
        </Button>
        <Button size="icon" title="New folder" aria-label="New folder" onClick={() => actions.onCreateFolder(targetDir)}>
          <FolderPlus />
        </Button>
        <Button size="icon" title="Import files (.m, data, .zip)" aria-label="Import files" onClick={() => filesInput.current?.click()}>
          <Upload />
        </Button>
        <Button size="icon" title="Import folder" aria-label="Import folder" onClick={() => folderInput.current?.click()}>
          <FolderUp />
        </Button>
        <Button size="icon" title="Download project as zip" aria-label="Download project as zip" onClick={actions.onExportZip}>
          <FileArchive />
        </Button>
        <Button size="icon" title="Restore example project" aria-label="Restore example project" onClick={actions.onResetProject}>
          <RotateCcw />
        </Button>
        <input
          ref={filesInput}
          type="file"
          multiple
          hidden
          onChange={(e) => {
            if (e.target.files?.length) actions.onImport(e.target.files);
            e.target.value = '';
          }}
        />
        <input
          ref={folderInput}
          type="file"
          hidden
          {...{ webkitdirectory: '' }}
          onChange={(e) => {
            if (e.target.files?.length) actions.onImport(e.target.files);
            e.target.value = '';
          }}
        />
      </div>
      <ul
        role="tree"
        aria-label="Project files"
        className="min-h-0 flex-1 overflow-auto py-1"
        onClick={(e) => {
          if (e.target === e.currentTarget) setSelected(null);
        }}
      >
        {tree.map((n) => row(n, 0))}
        {tree.length === 0 && <li className="px-3 py-2 text-sm text-muted-foreground">No files. Create or import one.</li>}
      </ul>
      {targetDir && (
        <p className="truncate border-t border-border px-2 py-1 text-xs text-muted-foreground" title={targetDir}>
          New files go to {targetDir}/
        </p>
      )}
    </section>
  );
}
