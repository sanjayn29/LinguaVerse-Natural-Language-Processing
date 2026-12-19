import { useId, type ButtonHTMLAttributes, type ReactNode } from 'react';
import { AlertTriangle, FlaskConical, Info, CheckCircle2, Cpu } from 'lucide-react';

export function cx(...c: Array<string | false | null | undefined>): string {
  return c.filter(Boolean).join(' ');
}

export function Card({ children, className, title, subtitle, actions, id }: { children: ReactNode; className?: string; title?: ReactNode; subtitle?: ReactNode; actions?: ReactNode; id?: string }) {
  return (
    <section id={id} className={cx('card p-4 sm:p-5', className)}>
      {(title || actions) && (
        <header className="mb-3 flex flex-wrap items-start justify-between gap-2">
          <div>
            {title && <h3 className="font-display text-base font-semibold sm:text-lg">{title}</h3>}
            {subtitle && <p className="mt-0.5 text-sm text-muted">{subtitle}</p>}
          </div>
          {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
        </header>
      )}
      {children}
    </section>
  );
}

type Variant = 'primary' | 'secondary' | 'ghost' | 'danger';
export function Button({ variant = 'secondary', size = 'md', className, children, ...rest }: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; size?: 'sm' | 'md' | 'lg' }) {
  const v: Record<Variant, string> = {
    primary: 'bg-violet text-white hover:brightness-110 shadow-sm',
    secondary: 'bg-card2 border border-line text-fg hover:border-violet/60',
    ghost: 'text-muted hover:text-fg hover:bg-card2',
    danger: 'bg-coral/10 text-coral border border-coral/30 hover:bg-coral/20',
  };
  const s = { sm: 'px-2.5 py-1 text-xs', md: 'px-3.5 py-2 text-sm', lg: 'px-5 py-2.5 text-base' }[size];
  return (
    <button type="button" className={cx('inline-flex items-center justify-center gap-1.5 rounded-lg font-medium transition disabled:cursor-not-allowed disabled:opacity-50', v[variant], s, className)} {...rest}>
      {children}
    </button>
  );
}

export function Badge({ children, tone = 'neutral', className }: { children: ReactNode; tone?: 'neutral' | 'violet' | 'cyan' | 'emerald' | 'amber' | 'coral'; className?: string }) {
  const t = {
    neutral: 'bg-card2 text-muted border-line',
    violet: 'bg-violet/10 text-violet border-violet/30',
    cyan: 'bg-cyan/10 text-cyan border-cyan/30',
    emerald: 'bg-emerald/10 text-emerald border-emerald/30',
    amber: 'bg-amber/10 text-amber border-amber/30',
    coral: 'bg-coral/10 text-coral border-coral/30',
  }[tone];
  return <span className={cx('inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-xs font-medium', t, className)}>{children}</span>;
}

export function Tabs<T extends string>({ tabs, value, onChange, className, size = 'md' }: { tabs: Array<{ id: T; label: ReactNode; icon?: ReactNode }>; value: T; onChange: (v: T) => void; className?: string; size?: 'sm' | 'md' }) {
  return (
    <div role="tablist" className={cx('flex flex-wrap gap-1 rounded-xl border border-line bg-card2 p-1', className)}>
      {tabs.map((t) => (
        <button
          key={t.id}
          role="tab"
          aria-selected={value === t.id}
          onClick={() => onChange(t.id)}
          className={cx('inline-flex items-center gap-1.5 rounded-lg font-medium transition', size === 'sm' ? 'px-2.5 py-1 text-xs' : 'px-3 py-1.5 text-sm', value === t.id ? 'bg-card text-fg shadow-sm ring-1 ring-violet/40' : 'text-muted hover:text-fg')}
        >
          {t.icon}
          {t.label}
        </button>
      ))}
    </div>
  );
}

export function Field({ label, children, hint }: { label: ReactNode; children: ReactNode; hint?: ReactNode }) {
  return (
    <label className="flex flex-col gap-1 text-sm">
      <span className="font-medium text-muted">{label}</span>
      {children}
      {hint && <span className="text-xs text-muted">{hint}</span>}
    </label>
  );
}

export const inputCls = 'w-full rounded-lg border border-line bg-card2 px-3 py-2 text-sm text-fg placeholder:text-muted/70 focus:border-violet focus:outline-none';

export function TextArea({ value, onChange, rows = 4, placeholder, label, maxLength = 20000, className }: { value: string; onChange: (v: string) => void; rows?: number; placeholder?: string; label?: string; maxLength?: number; className?: string }) {
  const id = useId();
  return (
    <div className={cx('flex flex-col gap-1', className)}>
      {label && (
        <label htmlFor={id} className="text-sm font-medium text-muted">
          {label}
        </label>
      )}
      <textarea id={id} value={value} maxLength={maxLength} onChange={(e) => onChange(e.target.value)} rows={rows} placeholder={placeholder} className={cx(inputCls, 'resize-y font-mono leading-relaxed')} />
      <span className="self-end text-[11px] text-muted">{[...value].length.toLocaleString()} / {maxLength.toLocaleString()} chars</span>
    </div>
  );
}

export function Slider({ label, value, min, max, step = 1, onChange, format }: { label: ReactNode; value: number; min: number; max: number; step?: number; onChange: (v: number) => void; format?: (v: number) => string }) {
  const id = useId();
  return (
    <div className="flex flex-col gap-1 text-sm">
      <div className="flex items-center justify-between">
        <label htmlFor={id} className="font-medium text-muted">
          {label}
        </label>
        <span className="font-mono text-xs text-fg">{format ? format(value) : value}</span>
      </div>
      <input id={id} type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
    </div>
  );
}

export function Select<T extends string | number>({ label, value, options, onChange }: { label?: ReactNode; value: T; options: Array<{ value: T; label: string }>; onChange: (v: T) => void }) {
  const id = useId();
  return (
    <div className="flex flex-col gap-1 text-sm">
      {label && (
        <label htmlFor={id} className="font-medium text-muted">
          {label}
        </label>
      )}
      <select id={id} className={inputCls} value={String(value)} onChange={(e) => onChange((typeof value === 'number' ? Number(e.target.value) : e.target.value) as T)}>
        {options.map((o) => (
          <option key={String(o.value)} value={String(o.value)}>
            {o.label}
          </option>
        ))}
      </select>
    </div>
  );
}

export function Toggle({ label, checked, onChange, description }: { label: ReactNode; checked: boolean; onChange: (v: boolean) => void; description?: string }) {
  return (
    <label className="flex cursor-pointer items-start gap-2 text-sm">
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} className="mt-0.5 h-4 w-4 accent-[var(--violet)]" />
      <span>
        <span className="font-medium">{label}</span>
        {description && <span className="block text-xs text-muted">{description}</span>}
      </span>
    </label>
  );
}

type CalloutKind = 'info' | 'warning' | 'illustrative' | 'real' | 'success' | 'error';
export function Callout({ kind = 'info', title, children, className }: { kind?: CalloutKind; title?: ReactNode; children?: ReactNode; className?: string }) {
  const cfg = {
    info: { icon: Info, cls: 'border-cyan/30 bg-cyan/5 text-fg', ic: 'text-cyan' },
    warning: { icon: AlertTriangle, cls: 'border-amber/30 bg-amber/5', ic: 'text-amber' },
    illustrative: { icon: FlaskConical, cls: 'border-amber/40 bg-amber/5', ic: 'text-amber' },
    real: { icon: Cpu, cls: 'border-emerald/30 bg-emerald/5', ic: 'text-emerald' },
    success: { icon: CheckCircle2, cls: 'border-emerald/30 bg-emerald/5', ic: 'text-emerald' },
    error: { icon: AlertTriangle, cls: 'border-coral/40 bg-coral/5', ic: 'text-coral' },
  }[kind];
  const Icon = cfg.icon;
  return (
    <div role={kind === 'error' ? 'alert' : undefined} className={cx('flex gap-2.5 rounded-xl border p-3 text-sm', cfg.cls, className)}>
      <Icon className={cx('mt-0.5 h-4 w-4 shrink-0', cfg.ic)} aria-hidden />
      <div className="min-w-0">
        {title && <div className="font-semibold">{title}</div>}
        {children && <div className="text-muted [&_strong]:text-fg">{children}</div>}
      </div>
    </div>
  );
}

/** Standard label distinguishing illustrative demos from real computation. */
export function SourceLabel({ kind, children }: { kind: 'computed' | 'illustrative' | 'curated' | 'model' | 'random-weights'; children?: ReactNode }) {
  const map = {
    computed: { tone: 'emerald' as const, text: 'Computed live in your browser' },
    illustrative: { tone: 'amber' as const, text: 'Illustrative — hand-designed, not model output' },
    curated: { tone: 'cyan' as const, text: 'Curated & verified example' },
    model: { tone: 'violet' as const, text: 'Pretrained model output' },
    'random-weights': { tone: 'amber' as const, text: 'Real math · random untrained weights' },
  }[kind];
  return (
    <Badge tone={map.tone}>
      {map.text}
      {children && <span className="font-normal opacity-80">· {children}</span>}
    </Badge>
  );
}

export function Stat({ label, value, sub, tone = 'violet' }: { label: ReactNode; value: ReactNode; sub?: ReactNode; tone?: 'violet' | 'cyan' | 'emerald' | 'amber' | 'coral' }) {
  const c = { violet: 'text-violet', cyan: 'text-cyan', emerald: 'text-emerald', amber: 'text-amber', coral: 'text-coral' }[tone];
  return (
    <div className="rounded-xl border border-line bg-card2 p-3">
      <div className="text-xs font-medium text-muted">{label}</div>
      <div className={cx('mt-1 font-display text-2xl font-semibold', c)}>{value}</div>
      {sub && <div className="mt-0.5 text-xs text-muted">{sub}</div>}
    </div>
  );
}

export function EmptyState({ children }: { children: ReactNode }) {
  return <div className="rounded-xl border border-dashed border-line p-6 text-center text-sm text-muted">{children}</div>;
}

export function Mono({ children, className }: { children: ReactNode; className?: string }) {
  return <span className={cx('font-mono text-[0.85em]', className)}>{children}</span>;
}

export function Kbd({ children }: { children: ReactNode }) {
  return <kbd className="rounded border border-line bg-card2 px-1.5 py-0.5 font-mono text-[11px] text-muted">{children}</kbd>;
}
