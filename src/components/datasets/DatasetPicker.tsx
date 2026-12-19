import { useState } from 'react';
import { CLASSIFICATION_DATASETS, type BuiltinDataset } from '../../datasets';
import { parseCSV, csvToDataset, validateDataset, toCSV, type DatasetValidation, type LabeledDataset } from '../../utils/csv';
import { downloadBlob } from '../../utils/export';
import { FileDrop, MAX_UPLOAD_BYTES } from '../common/FileDrop';
import { Badge, Button, Callout, Select, Tabs, inputCls } from '../common/ui';

export interface ActiveDataset extends LabeledDataset {
  id: string;
  name: string;
  description: string;
}

/** Choose a built-in dataset, upload a CSV (with column mapping), or paste "label<TAB>text" rows. Everything stays in the browser. */
export function DatasetPicker({ value, onChange, builtins = CLASSIFICATION_DATASETS }: { value: ActiveDataset; onChange: (d: ActiveDataset) => void; builtins?: BuiltinDataset[] }) {
  const [mode, setMode] = useState<'builtin' | 'csv' | 'paste'>('builtin');
  const [rows, setRows] = useState<string[][] | null>(null);
  const [fileName, setFileName] = useState('');
  const [textCol, setTextCol] = useState(0);
  const [labelCol, setLabelCol] = useState(1);
  const [validation, setValidation] = useState<DatasetValidation | null>(null);
  const [paste, setPaste] = useState('positive\tI love this\nnegative\tI hate this\npositive\tWonderful and great\nnegative\tAwful and terrible\npositive\tReally enjoyed it\nnegative\tNot worth it');
  const [err, setErr] = useState('');

  const onFiles = async (files: File[]) => {
    setErr('');
    const f = files[0];
    if (!f) return;
    if (!/\.(csv|tsv|txt)$/i.test(f.name)) return setErr('Please upload a .csv file.');
    if (f.size > MAX_UPLOAD_BYTES) return setErr(`File is ${(f.size / 1e6).toFixed(1)} MB; the limit is ${MAX_UPLOAD_BYTES / 1e6} MB.`);
    try {
      const text = await f.text();
      const parsed = parseCSV(text);
      if (parsed.length < 2) return setErr('The file has no data rows.');
      setRows(parsed);
      setFileName(f.name);
      const header = parsed[0].map((h) => h.toLowerCase());
      const ti = header.findIndex((h) => /text|message|review|sentence|content/.test(h));
      const li = header.findIndex((h) => /label|class|category|sentiment|target/.test(h));
      setTextCol(ti >= 0 ? ti : 0);
      setLabelCol(li >= 0 ? li : Math.min(1, parsed[0].length - 1));
      setValidation(null);
    } catch (e) {
      setErr(`Could not read the file: ${(e as Error).message}`);
    }
  };

  const applyCSV = () => {
    if (!rows) return;
    const { data, validation: v } = csvToDataset(rows, textCol, labelCol);
    setValidation(v);
    if (v.ok) onChange({ ...data, id: 'upload', name: fileName, description: `Uploaded CSV: ${data.texts.length} samples` });
  };

  const applyPaste = () => {
    const lines = paste.split('\n').map((l) => l.trim()).filter(Boolean);
    const texts: string[] = [];
    const labels: string[] = [];
    for (const l of lines) {
      const m = l.match(/^([^\t,]+)[\t,]\s*(.+)$/);
      if (m) {
        labels.push(m[1].trim());
        texts.push(m[2].trim());
      }
    }
    const v = validateDataset({ texts, labels });
    if (lines.length !== texts.length) v.warnings.push(`${lines.length - texts.length} line(s) skipped: use "label<TAB>text" or "label,text".`);
    setValidation(v);
    if (v.ok) onChange({ texts, labels, id: 'paste', name: 'Pasted data', description: `${texts.length} pasted samples` });
  };

  const labelCounts = value.labels.reduce<Record<string, number>>((a, l) => ({ ...a, [l]: (a[l] ?? 0) + 1 }), {});

  return (
    <div className="flex flex-col gap-3">
      <Tabs size="sm" value={mode} onChange={setMode} tabs={[{ id: 'builtin', label: 'Built-in' }, { id: 'csv', label: 'Upload CSV' }, { id: 'paste', label: 'Paste' }]} />
      {mode === 'builtin' && (
        <Select<string>
          label="Dataset"
          value={builtins.some((b) => b.id === value.id) ? value.id : builtins[0].id}
          onChange={(id) => onChange(builtins.find((b) => b.id === id)!)}
          options={builtins.map((b) => ({ value: b.id, label: `${b.name} (${b.texts.length})` }))}
        />
      )}
      {mode === 'csv' && (
        <div className="flex flex-col gap-2">
          <FileDrop accept=".csv,.tsv,.txt,text/csv" onFiles={onFiles}>
            <span>Drop a CSV with a text column and a label column</span>
          </FileDrop>
          {rows && (
            <>
              <div className="text-xs text-muted">
                {fileName}: {rows.length - 1} rows, {rows[0].length} columns
              </div>
              <Select<number> label="Text column" value={textCol} onChange={setTextCol} options={rows[0].map((h, i) => ({ value: i, label: h || `column ${i + 1}` }))} />
              <Select<number> label="Label column" value={labelCol} onChange={setLabelCol} options={rows[0].map((h, i) => ({ value: i, label: h || `column ${i + 1}` }))} />
              <div className="max-h-32 overflow-auto rounded-lg border border-line text-xs">
                <table className="w-full">
                  <tbody>
                    {rows.slice(0, 6).map((r, i) => (
                      <tr key={i} className={i === 0 ? 'bg-card2 font-semibold' : 'border-t border-line'}>
                        {r.map((c, j) => (
                          <td key={j} className="max-w-[10rem] truncate p-1">
                            {c}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <Button variant="primary" size="sm" onClick={applyCSV}>
                Use this dataset
              </Button>
            </>
          )}
        </div>
      )}
      {mode === 'paste' && (
        <div className="flex flex-col gap-2">
          <textarea className={`${inputCls} font-mono`} rows={6} value={paste} onChange={(e) => setPaste(e.target.value)} aria-label="Paste labelled data" />
          <Button variant="primary" size="sm" onClick={applyPaste}>
            Use pasted data
          </Button>
        </div>
      )}
      {err && <Callout kind="error">{err}</Callout>}
      {validation && validation.errors.length > 0 && <Callout kind="error" title="Dataset rejected">{validation.errors.join(' ')}</Callout>}
      {validation && validation.warnings.length > 0 && <Callout kind="warning">{validation.warnings.join(' ')}</Callout>}
      <div className="rounded-xl border border-line bg-card2/50 p-3 text-sm">
        <div className="font-semibold">{value.name}</div>
        <div className="text-xs text-muted">{value.description}</div>
        <div className="mt-2 flex flex-wrap gap-1">
          {Object.entries(labelCounts).map(([l, c]) => (
            <Badge key={l}>
              {l}: {c}
            </Badge>
          ))}
        </div>
        <Button
          size="sm"
          variant="ghost"
          className="mt-2"
          onClick={() => downloadBlob(new Blob([toCSV([['text', 'label'], ...value.texts.map((t, i) => [t, value.labels[i]])])], { type: 'text/csv' }), `${value.id}.csv`)}
        >
          Download as CSV
        </Button>
      </div>
    </div>
  );
}
