import { Suspense, useEffect, useState } from 'react';
import { Outlet, useLocation } from 'react-router-dom';
import { Sidebar } from './Sidebar';
import { TopBar } from './TopBar';
import { LinguaGuide } from './LinguaGuide';
import { useSettings } from '../../stores/settings';
import { useProgress } from '../../stores/progress';
import { useGuide } from '../../stores/guide';
import { navBySlug } from '../../content/modules';
import { cx } from '../common/ui';

export function PageLoader() {
  return (
    <div className="flex h-64 items-center justify-center text-sm text-muted" role="status">
      <span className="mr-2 h-4 w-4 animate-spin rounded-full border-2 border-violet border-t-transparent" /> Loading laboratory…
    </div>
  );
}

export function Layout() {
  const [mobileOpen, setMobileOpen] = useState(false);
  const { theme, presentation, reducedMotion } = useSettings();
  const loc = useLocation();
  const visit = useProgress((s) => s.visit);
  const tick = useProgress((s) => s.tick);
  const setModule = useGuide((s) => s.setModule);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', theme === 'dark');
  }, [theme]);
  useEffect(() => {
    document.documentElement.classList.toggle('reduce-motion', reducedMotion);
  }, [reducedMotion]);

  useEffect(() => {
    const slug = loc.pathname.split('/')[1] ?? '';
    const entry = navBySlug(slug);
    if (entry && entry.slug) visit(entry.slug);
    setModule(entry?.kind === 'module' ? entry.slug : null);
    document.title = entry && entry.slug ? `${entry.title} · LinguaVerse` : 'LinguaVerse — NLP Visual Learning Studio';
    window.scrollTo({ top: 0 });
  }, [loc.pathname, visit, setModule]);

  // learning time: counts only while the tab is visible
  useEffect(() => {
    const id = window.setInterval(() => {
      if (document.visibilityState === 'visible') tick(30);
    }, 30000);
    return () => window.clearInterval(id);
  }, [tick]);

  return (
    <div className={cx('flex min-h-screen', presentation && 'presentation')}>
      <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:left-2 focus:top-2 focus:z-50 focus:rounded focus:bg-violet focus:px-3 focus:py-2 focus:text-white">
        Skip to content
      </a>
      <Sidebar mobileOpen={mobileOpen} onClose={() => setMobileOpen(false)} />
      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar onMenu={() => setMobileOpen(true)} />
        <main id="main" className="mx-auto w-full max-w-[1500px] flex-1 px-3 py-5 sm:px-6">
          <Suspense fallback={<PageLoader />}>
            <Outlet />
          </Suspense>
        </main>
      </div>
      <LinguaGuide />
    </div>
  );
}
