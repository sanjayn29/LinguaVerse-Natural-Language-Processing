import { useRef, useState, type ReactNode } from 'react';
import { Upload } from 'lucide-react';
import { cx } from './ui';

export const MAX_UPLOAD_BYTES = 5 * 1024 * 1024;

/** Accessible drag-and-drop / click file picker. Files never leave the browser. */
export function FileDrop({ accept, onFiles, children, multiple = false }: { accept: string; onFiles: (files: File[]) => void; children?: ReactNode; multiple?: boolean }) {
  const ref = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  return (
    <div
      role="button"
      tabIndex={0}
      onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && ref.current?.click()}
      onClick={() => ref.current?.click()}
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        onFiles([...e.dataTransfer.files]);
      }}
      className={cx('flex cursor-pointer flex-col items-center justify-center gap-1 rounded-xl border border-dashed p-4 text-center text-sm transition', over ? 'border-violet bg-violet/5' : 'border-line hover:border-violet/60')}
    >
      <Upload className="h-5 w-5 text-violet" aria-hidden />
      {children ?? <span>Drop a file or click to upload</span>}
      <span className="text-xs text-muted">Processed locally in your browser — nothing is uploaded to a server.</span>
      <input
        ref={ref}
        type="file"
        accept={accept}
        multiple={multiple}
        className="hidden"
        onChange={(e) => {
          onFiles([...(e.target.files ?? [])]);
          e.target.value = '';
        }}
      />
    </div>
  );
}
