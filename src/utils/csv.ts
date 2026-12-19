/** RFC-4180-ish CSV parser supporting quoted fields, escaped quotes and CRLF. */
export function parseCSV(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = '';
  let inQuotes = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (inQuotes) {
      if (c === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i++;
        } else inQuotes = false;
      } else field += c;
    } else if (c === '"') inQuotes = true;
    else if (c === ',') {
      row.push(field);
      field = '';
    } else if (c === '\n' || c === '\r') {
      if (c === '\r' && text[i + 1] === '\n') i++;
      row.push(field);
      field = '';
      if (row.some((f) => f.trim() !== '')) rows.push(row);
      row = [];
    } else field += c;
  }
  row.push(field);
  if (row.some((f) => f.trim() !== '')) rows.push(row);
  return rows;
}

function escapeField(v: unknown): string {
  const s = v === null || v === undefined ? '' : String(v);
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

export function toCSV(rows: unknown[][]): string {
  return rows.map((r) => r.map(escapeField).join(',')).join('\n');
}

export interface LabeledDataset {
  texts: string[];
  labels: string[];
}

export interface DatasetValidation {
  ok: boolean;
  errors: string[];
  warnings: string[];
}

export const MAX_SAMPLES = 5000;
export const MAX_TEXT_LENGTH = 5000;

export function csvToDataset(rows: string[][], textCol: number, labelCol: number): { data: LabeledDataset; validation: DatasetValidation } {
  const errors: string[] = [];
  const warnings: string[] = [];
  const texts: string[] = [];
  const labels: string[] = [];
  if (rows.length < 2) errors.push('The CSV needs a header row and at least one data row.');
  const header = rows[0] ?? [];
  if (textCol < 0 || textCol >= header.length) errors.push('Selected text column does not exist.');
  if (labelCol < 0 || labelCol >= header.length) errors.push('Selected label column does not exist.');
  if (textCol === labelCol) errors.push('Text and label columns must be different.');
  if (errors.length) return { data: { texts, labels }, validation: { ok: false, errors, warnings } };
  let skipped = 0;
  for (const r of rows.slice(1)) {
    const t = (r[textCol] ?? '').trim();
    const l = (r[labelCol] ?? '').trim();
    if (!t || !l) {
      skipped++;
      continue;
    }
    texts.push(t.slice(0, MAX_TEXT_LENGTH));
    labels.push(l);
    if (texts.length >= MAX_SAMPLES) {
      warnings.push(`Only the first ${MAX_SAMPLES} samples were loaded (browser limit).`);
      break;
    }
  }
  if (skipped) warnings.push(`${skipped} row(s) skipped because the text or label was empty.`);
  return { data: { texts, labels }, validation: validateDataset({ texts, labels }, errors, warnings) };
}

export function validateDataset(d: LabeledDataset, errors: string[] = [], warnings: string[] = []): DatasetValidation {
  if (d.texts.length !== d.labels.length) errors.push('Number of texts and labels differ.');
  if (d.texts.length < 4) errors.push('At least 4 labelled samples are required to train and test a model.');
  const counts = new Map<string, number>();
  for (const l of d.labels) counts.set(l, (counts.get(l) ?? 0) + 1);
  if (counts.size < 2) errors.push('At least two distinct labels are required for classification.');
  for (const [l, c] of counts) if (c < 2) warnings.push(`Label "${l}" has only ${c} sample — it may not appear in both train and test sets.`);
  if (counts.size > 50) warnings.push('More than 50 distinct labels — check that the correct label column was selected.');
  return { ok: errors.length === 0, errors, warnings };
}
