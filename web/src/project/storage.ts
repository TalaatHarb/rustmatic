// Persists the project and editor session in IndexedDB.
import { get, set } from 'idb-keyval';
import { defaultProject } from './defaults';
import type { Project } from './vfs';

const PROJECT_KEY = 'rustmatic.project.v1';
const SESSION_KEY = 'rustmatic.session.v1';

export interface EditorSession {
  tabs: string[];
  active: string | null;
  /** Unsaved buffer contents by path. */
  buffers: Record<string, string>;
}

function isProject(v: unknown): v is Project {
  const p = v as Project;
  return !!p && typeof p.files === 'object' && Array.isArray(p.folders);
}

export async function loadProject(): Promise<{ project: Project; fresh: boolean }> {
  try {
    const stored = await get(PROJECT_KEY);
    if (isProject(stored)) return { project: stored, fresh: false };
  } catch {
    // IndexedDB unavailable (private mode): fall back to the defaults.
  }
  return { project: defaultProject(), fresh: true };
}

export async function saveProject(project: Project): Promise<void> {
  try {
    await set(PROJECT_KEY, project);
  } catch {
    // ignore: persistence is best-effort
  }
}

export async function loadSession(): Promise<EditorSession | null> {
  try {
    const s = (await get(SESSION_KEY)) as EditorSession | undefined;
    return s && Array.isArray(s.tabs) ? s : null;
  } catch {
    return null;
  }
}

export async function saveSession(session: EditorSession): Promise<void> {
  try {
    await set(SESSION_KEY, session);
  } catch {
    // ignore
  }
}
