import { NavLink } from 'react-router-dom';
import { ChevronsLeft, ChevronsRight, CheckCircle2 } from 'lucide-react';
import { NAV, ROADMAP_MODULES } from '../../content/modules';
import { useSettings } from '../../stores/settings';
import { useProgress, STAGES } from '../../stores/progress';
import { cx } from '../common/ui';

const sidebarEntries = NAV.filter((entry) => entry.kind === 'overview' || ROADMAP_MODULES.includes(entry));

export function Sidebar({ mobileOpen, onClose }: { mobileOpen: boolean; onClose: () => void }) {
  const collapsed = useSettings((s) => s.sidebarCollapsed);
  const set = useSettings((s) => s.set);
  const stages = useProgress((s) => s.stages);
  const narrow = collapsed && !mobileOpen;
  return (
    <>
      {mobileOpen && <div className="fixed inset-0 z-30 bg-black/50 lg:hidden" onClick={onClose} aria-hidden />}
      <aside
        className={cx(
          'fixed inset-y-0 left-0 z-40 flex flex-col border-r border-line bg-bg2 transition-all duration-300 lg:sticky lg:top-0 lg:h-screen lg:translate-x-0',
          narrow ? 'w-[4.25rem]' : 'w-72',
          mobileOpen ? 'translate-x-0' : '-translate-x-full',
        )}
        aria-label="Main navigation"
      >
        <div className="flex items-center gap-2 px-4 py-4">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-violet font-display text-lg font-bold text-white">L</div>
          {!narrow && (
            <div className="min-w-0">
              <div className="font-display text-lg font-bold leading-tight">LinguaVerse</div>
              <div className="truncate text-[11px] text-muted">From Words to Intelligence</div>
            </div>
          )}
        </div>
        <nav className="flex-1 overflow-y-auto px-2 pb-4 scrollbar-thin">
          {sidebarEntries.map((n, i) => {
            const done = n.kind === 'module' && (stages[n.slug]?.length ?? 0) >= STAGES.length;
            const showPhase = !narrow && n.phase && sidebarEntries[i - 1]?.phase !== n.phase;
            return (
              <div key={n.num}>
                {showPhase && <div className="mt-3 mb-1 px-3 text-[10px] font-semibold uppercase tracking-widest text-muted/80">{n.phase}</div>}
                <NavLink
                  to={`/${n.slug}`}
                  end={n.slug === ''}
                  onClick={onClose}
                  title={narrow ? `${n.num} — ${n.title}` : undefined}
                  className={({ isActive }) =>
                    cx('group flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm transition', isActive ? 'bg-violet/15 text-fg ring-1 ring-violet/30' : 'text-muted hover:bg-card hover:text-fg')
                  }
                >
                  <n.icon className="h-4 w-4 shrink-0" aria-hidden />
                  {!narrow && (
                    <>
                      <span className="font-mono text-[11px] text-muted/80">{n.num}</span>
                      <span className="flex-1 truncate">{n.title}</span>
                      {done && <CheckCircle2 className="h-3.5 w-3.5 text-emerald" aria-label="completed" />}
                    </>
                  )}
                </NavLink>
              </div>
            );
          })}
        </nav>
        <button
          onClick={() => set({ sidebarCollapsed: !collapsed })}
          className="hidden items-center justify-center gap-2 border-t border-line py-3 text-xs text-muted hover:text-fg lg:flex"
          aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        >
          {collapsed ? <ChevronsRight className="h-4 w-4" /> : <ChevronsLeft className="h-4 w-4" />}
          {!collapsed && 'Collapse'}
        </button>
      </aside>
    </>
  );
}
