import { useEffect, useMemo, useRef, useState } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { Menu, Search, Sun, Moon, Presentation, Settings, ChevronRight, X } from 'lucide-react';
import { NAV, navBySlug } from '../../content/modules';
import { LESSONS } from '../../content/lessons';
import { useSettings } from '../../stores/settings';
import { useProgress } from '../../stores/progress';
import { cx, Kbd, Toggle, Slider, Select, Button } from '../common/ui';

interface SearchItem {
  slug: string;
  title: string;
  context: string;
}

function buildIndex(): SearchItem[] {
  const items: SearchItem[] = NAV.map((n) => ({ slug: n.slug, title: `${n.num} ${n.title}`, context: n.short }));
  for (const l of LESSONS) {
    const mod = navBySlug(l.slug)!;
    for (const s of l.sections) items.push({ slug: l.slug, title: s.title, context: mod.title });
    for (const [t, d] of l.terminology) items.push({ slug: l.slug, title: t, context: `${mod.title} · ${d}` });
  }
  return items;
}

function SearchBox() {
  const [q, setQ] = useState('');
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const ref = useRef<HTMLInputElement>(null);
  const nav = useNavigate();
  const index = useMemo(buildIndex, []);
  const results = useMemo(() => {
    const t = q.trim().toLowerCase();
    if (!t) return [];
    return index.filter((i) => i.title.toLowerCase().includes(t) || i.context.toLowerCase().includes(t)).slice(0, 8);
  }, [q, index]);
  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        ref.current?.focus();
      }
    };
    window.addEventListener('keydown', h);
    return () => window.removeEventListener('keydown', h);
  }, []);
  const go = (i: SearchItem) => {
    nav(`/${i.slug}`);
    setQ('');
    setOpen(false);
  };
  return (
    <div className="relative hidden w-full max-w-sm md:block">
      <Search className="pointer-events-none absolute left-2.5 top-2.5 h-4 w-4 text-muted" aria-hidden />
      <input
        ref={ref}
        role="combobox"
        aria-expanded={open && results.length > 0}
        aria-label="Search topics"
        value={q}
        onChange={(e) => {
          setQ(e.target.value);
          setOpen(true);
          setActive(0);
        }}
        onFocus={() => setOpen(true)}
        onBlur={() => setTimeout(() => setOpen(false), 150)}
        onKeyDown={(e) => {
          if (e.key === 'ArrowDown') setActive((a) => Math.min(results.length - 1, a + 1));
          if (e.key === 'ArrowUp') setActive((a) => Math.max(0, a - 1));
          if (e.key === 'Enter' && results[active]) go(results[active]);
          if (e.key === 'Escape') setOpen(false);
        }}
        placeholder="Search topics, terms…"
        className="w-full rounded-lg border border-line bg-card2 py-2 pl-8 pr-12 text-sm focus:border-violet focus:outline-none"
      />
      <span className="absolute right-2 top-2">
        <Kbd>Ctrl K</Kbd>
      </span>
      {open && results.length > 0 && (
        <ul role="listbox" className="absolute z-50 mt-1 w-full overflow-hidden rounded-xl border border-line bg-card shadow-xl">
          {results.map((r, i) => (
            <li key={`${r.slug}-${r.title}-${i}`} role="option" aria-selected={i === active}>
              <button onMouseDown={() => go(r)} className={cx('block w-full px-3 py-2 text-left', i === active ? 'bg-violet/10' : 'hover:bg-card2')}>
                <div className="text-sm font-medium">{r.title}</div>
                <div className="truncate text-xs text-muted">{r.context}</div>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function SettingsPanel({ onClose }: { onClose: () => void }) {
  const s = useSettings();
  const reset = useProgress((p) => p.reset);
  return (
    <div className="absolute right-0 top-11 z-50 w-80 rounded-xl border border-line bg-card p-4 shadow-xl" role="dialog" aria-label="Settings">
      <div className="mb-3 flex items-center justify-between">
        <div className="font-display font-semibold">Settings</div>
        <button onClick={onClose} aria-label="Close settings">
          <X className="h-4 w-4" />
        </button>
      </div>
      <div className="flex flex-col gap-3">
        <Select label="Explanation level" value={s.level} onChange={(v) => s.set({ level: v })} options={[{ value: 'beginner', label: 'Beginner' }, { value: 'intermediate', label: 'Intermediate' }, { value: 'advanced', label: 'Advanced' }]} />
        <Slider label="Default animation speed" min={0.25} max={3} step={0.25} value={s.animationSpeed} onChange={(v) => s.set({ animationSpeed: v })} format={(v) => `${v}×`} />
        <Toggle label="Reduce motion" checked={s.reducedMotion} onChange={(v) => s.set({ reducedMotion: v })} description="Minimizes transitions (also follows your OS setting)." />
        <Toggle label="Narration (text-to-speech)" checked={s.narration} onChange={(v) => s.set({ narration: v })} description="Reads each theater step aloud using your browser's speech engine." />
        <Toggle label="Presentation mode" checked={s.presentation} onChange={(v) => s.set({ presentation: v })} description="Larger text and hide/reveal answers for classrooms." />
        <Button
          variant="danger"
          size="sm"
          onClick={() => {
            if (confirm('Reset all learning progress, experiments and assessment history stored in this browser?')) reset();
          }}
        >
          Reset learning progress
        </Button>
      </div>
    </div>
  );
}

export function TopBar({ onMenu }: { onMenu: () => void }) {
  const loc = useLocation();
  const slug = loc.pathname.split('/')[1] ?? '';
  const entry = navBySlug(slug);
  const { theme, toggleTheme, presentation, set } = useSettings();
  const [settings, setSettings] = useState(false);
  return (
    <header className="sticky top-0 z-20 flex items-center gap-3 border-b border-line glass px-3 py-2.5 sm:px-5">
      <button className="rounded-lg p-1.5 lg:hidden" onClick={onMenu} aria-label="Open navigation">
        <Menu className="h-5 w-5" />
      </button>
      <nav aria-label="Breadcrumb" className="flex min-w-0 items-center gap-1 text-sm text-muted">
        <Link to="/" className="hover:text-fg">
          LinguaVerse
        </Link>
        {entry && entry.slug && (
          <>
            <ChevronRight className="h-3.5 w-3.5 shrink-0" />
            <span className="truncate text-fg">
              <span className="font-mono text-xs text-muted">{entry.num}</span> {entry.title}
            </span>
          </>
        )}
      </nav>
      <div className="flex flex-1 justify-end gap-2 sm:gap-3">
        <SearchBox />
        <button onClick={() => set({ presentation: !presentation })} className={cx('rounded-lg border border-line p-2', presentation ? 'bg-violet text-white' : 'bg-card2')} aria-pressed={presentation} aria-label="Presentation mode" title="Presentation mode">
          <Presentation className="h-4 w-4" />
        </button>
        <button onClick={toggleTheme} className="rounded-lg border border-line bg-card2 p-2" aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}>
          {theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </button>
        <div className="relative">
          <button onClick={() => setSettings((s) => !s)} className="rounded-lg border border-line bg-card2 p-2" aria-label="Settings" aria-expanded={settings}>
            <Settings className="h-4 w-4" />
          </button>
          {settings && <SettingsPanel onClose={() => setSettings(false)} />}
        </div>
      </div>
    </header>
  );
}
