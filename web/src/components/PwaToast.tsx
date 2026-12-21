import { useEffect } from 'react';
import { useRegisterSW } from 'virtual:pwa-register/react';
import { RefreshCw, WifiOff, X } from 'lucide-react';
import { Button } from './ui/button';
import { cn } from '@/lib/utils';

const UPDATE_CHECK_MS = 60 * 60 * 1000;

/**
 * Registers the service worker and shows a small toast when the app is ready offline or when
 * a new version is waiting. Updates are applied only when the user reloads from the toast.
 */
export function PwaToast({ className }: { className?: string }) {
  const {
    needRefresh: [needRefresh, setNeedRefresh],
    offlineReady: [offlineReady, setOfflineReady],
    updateServiceWorker,
  } = useRegisterSW({
    onRegisteredSW(_url, registration) {
      if (registration) setInterval(() => registration.update().catch(() => {}), UPDATE_CHECK_MS);
    },
  });

  useEffect(() => {
    if (!offlineReady) return;
    const t = setTimeout(() => setOfflineReady(false), 5000);
    return () => clearTimeout(t);
  }, [offlineReady, setOfflineReady]);

  if (!needRefresh && !offlineReady) return null;

  const close = () => {
    setNeedRefresh(false);
    setOfflineReady(false);
  };

  return (
    <div
      role="status"
      className={cn(
        'fixed z-40 flex max-w-[calc(100vw-1.5rem)] items-center gap-2 rounded-lg border border-border bg-panel py-1.5 pr-1.5 pl-3 text-sm shadow-lg',
        className,
      )}
    >
      {needRefresh ? (
        <>
          <span>A new version is available.</span>
          <Button size="sm" variant="primary" onClick={() => updateServiceWorker()}>
            <RefreshCw /> Reload
          </Button>
        </>
      ) : (
        <span className="flex items-center gap-2">
          <WifiOff className="size-4 shrink-0 text-muted-foreground" /> Ready to work offline.
        </span>
      )}
      <Button size="icon" aria-label="Dismiss" title="Dismiss" onClick={close}>
        <X />
      </Button>
    </div>
  );
}
