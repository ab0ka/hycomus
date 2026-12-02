// Курстық жұмыс құрастырушысының көмекші функциялары (ЕҰУ талаптары).
const fs = require('fs');
const d = require('docx');
const {
  Paragraph, TextRun, AlignmentType, HeadingLevel, Table, TableRow, TableCell,
  WidthType, BorderStyle, ImageRun, PageBreak, TabStopType, VerticalAlign,
} = d;

const FONT = 'Times New Roman';
const SZ = 28;            // 14 pt
const TSZ = 24;           // кестедегі мәтін 12 pt
const IND = 709;          // 1,25 см
const TEXT_W = 9638;      // A4 − (3 см + 1 см)

// ---------------- сілтемелер ----------------
const REFS = {};
const ORDER = [];
function defRefs(obj) { Object.assign(REFS, obj); }
function citeNum(key) {
  if (!REFS[key]) throw new Error('unknown ref ' + key);
  let n = ORDER.indexOf(key);
  if (n < 0) { ORDER.push(key); n = ORDER.length - 1; }
  return n + 1;
}

// ---------------- мәтін белгілеуі ----------------
// **жуан**, //курсив//, _{төменгі}, ^{жоғарғы}, [@a,@b] сілтеме
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*.+?\*\*|\/\/.+?\/\/|_\{.+?\}|\^\{.+?\}|\[@[^\]]+\])/g;
  let last = 0, m;
  const push = (t, o = {}) => { if (t) out.push(new TextRun({ text: t, font: FONT, size: base.size || SZ, ...base, ...o })); };
  while ((m = re.exec(text))) {
    push(text.slice(last, m.index));
    const tok = m[0];
    if (tok.startsWith('**')) runs(tok.slice(2, -2), { ...base, bold: true }).forEach(r => out.push(r));
    else if (tok.startsWith('//')) runs(tok.slice(2, -2), { ...base, italics: true }).forEach(r => out.push(r));
    else if (tok.startsWith('_{')) push(tok.slice(2, -1), { subScript: true });
    else if (tok.startsWith('^{')) push(tok.slice(2, -1), { superScript: true });
    else {
      const keys = tok.slice(1, -1).split(/[,;]/).map(s => s.trim().replace(/^@/, ''));
      const nums = keys.map(citeNum).sort((a, b) => a - b);
      push('[' + compress(nums) + ']');
    }
    last = m.index + tok.length;
  }
  push(text.slice(last));
  return out;
}
function compress(nums) {
  const parts = []; let i = 0;
  while (i < nums.length) {
    let j = i;
    while (j + 1 < nums.length && nums[j + 1] === nums[j] + 1) j++;
    parts.push(j - i >= 2 ? `${nums[i]}–${nums[j]}` : nums.slice(i, j + 1).join(', '));
    i = j + 1;
  }
  return parts.join(', ');
}

const sp = { line: 240, before: 0, after: 0 };
function P(text, o = {}) {
  return new Paragraph({
    alignment: o.align || AlignmentType.JUSTIFIED,
    indent: o.noIndent ? undefined : { firstLine: o.firstLine ?? IND, left: o.left },
    spacing: { ...sp, ...(o.spacing || {}) },
    keepNext: o.keepNext, keepLines: o.keepLines,
    children: runs(text, o.run || {}),
  });
}
// тізім элементі: «– мәтін» немесе «1) мәтін», абзац шегінісімен
function LI(text, mark = '–') { return P(`${mark} ${text}`); }
function H1(text, o = {}) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1, alignment: o.align || AlignmentType.CENTER,
    pageBreakBefore: o.noBreak ? false : true,
    spacing: { before: 0, after: 280, line: 240 }, keepNext: true,
    indent: o.align === AlignmentType.LEFT ? { firstLine: IND } : undefined,
    children: [new TextRun({ text, font: FONT, size: SZ, bold: true })],
  });
}
function H2(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2, alignment: AlignmentType.LEFT,
    indent: { firstLine: IND }, spacing: { before: 280, after: 280, line: 240 }, keepNext: true,
    children: [new TextRun({ text, font: FONT, size: SZ, bold: true })],
  });
}
let EQ = 0;
function EQN(text) {
  EQ += 1;
  return new Paragraph({
    tabStops: [{ type: TabStopType.CENTER, position: Math.round(TEXT_W / 2) }, { type: TabStopType.RIGHT, position: TEXT_W }],
    spacing: { before: 120, after: 120, line: 240 },
    children: [new TextRun({ text: '\t', font: FONT, size: SZ }), ...runs(text, { italics: false }),
      new TextRun({ text: `\t(${EQ})`, font: FONT, size: SZ })],
  });
}
const eqNo = () => EQ;

// ---------------- кестелер ----------------
let TB = 0;
function tableCaption(title, label) {
  return new Paragraph({
    alignment: AlignmentType.LEFT, keepNext: true, spacing: { before: 120, after: 60, line: 240 },
    children: [new TextRun({ text: `Кесте ${label} – ${title}`, font: FONT, size: SZ })],
  });
}
const b1 = { style: BorderStyle.SINGLE, size: 4, color: '000000' };
const borders = { top: b1, bottom: b1, left: b1, right: b1 };
function cell(text, w, o = {}) {
  const paras = String(text).split('\n').map(line => new Paragraph({
    alignment: o.align || AlignmentType.LEFT, spacing: { line: 240, before: 0, after: 0 },
    children: runs(line, { size: o.size || TSZ, bold: o.bold }),
  }));
  return new TableCell({
    borders, width: { size: w, type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
    margins: { top: 40, bottom: 40, left: 90, right: 90 }, children: paras,
    shading: o.shade ? { type: d.ShadingType.CLEAR, color: 'auto', fill: 'E7E7E7' } : undefined,
  });
}
// rows: массивтер массиві; бірінші жол — тақырып. widths — үлестер.
function TABLE(title, rows, fr, o = {}) {
  if (!o.noCaption && !o.label) TB += 1;
  const label = o.label || String(TB);
  const sum = fr.reduce((a, b) => a + b, 0);
  const widths = fr.map(f => Math.floor(TEXT_W * f / sum));
  widths[widths.length - 1] += TEXT_W - widths.reduce((a, b) => a + b, 0);
  const trs = rows.map((r, ri) => new TableRow({
    tableHeader: ri === 0, cantSplit: true,
    children: r.map((c, ci) => cell(c, widths[ci], {
      bold: ri === 0 || (o.boldRows || []).includes(ri), shade: ri === 0,
      align: (ri === 0 || (o.center || []).includes(ci)) ? AlignmentType.CENTER : AlignmentType.LEFT,
      size: o.size,
    })),
  }));
  const after = new Paragraph({ spacing: { before: 0, after: 120 }, children: [] });
  const out = [];
  if (!o.noCaption) out.push(tableCaption(title, label));
  out.push(new Table({ width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: widths, rows: trs }), after);
  return out;
}
const tbNo = () => TB;

// ---------------- суреттер ----------------
let FG = 0;
function FIG(path, title, widthCm = 16, o = {}) {
  if (!o.label) FG += 1;
  const label = o.label || String(FG);
  const buf = fs.readFileSync(path);
  // PNG өлшемін оқу
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const wpx = Math.round(widthCm / 2.54 * 96);
  const hpx = Math.round(wpx * h / w);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 },
      children: [new ImageRun({ type: 'png', data: buf, transformation: { width: wpx, height: hpx } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 0, after: 200, line: 240 },
      children: [new TextRun({ text: `Сурет ${label} – ${title}`, font: FONT, size: SZ })] }),
  ];
}
const fgNo = () => FG;

// ---------------- код ----------------
function CODE(src, size = 18) {
  return src.replace(/\t/g, '    ').split('\n').map(line => new Paragraph({
    spacing: { line: 240, before: 0, after: 0 }, alignment: AlignmentType.LEFT,
    children: [new TextRun({ text: line.length ? line : ' ', font: 'Courier New', size })],
  }));
}
function CODEBOX(src, size = 20) {
  const paras = CODE(src, size);
  return [new Table({
    width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: [TEXT_W],
    rows: [new TableRow({ children: [new TableCell({ borders, width: { size: TEXT_W, type: WidthType.DXA },
      margins: { top: 80, bottom: 80, left: 140, right: 140 }, children: paras })] })],
  }), new Paragraph({ spacing: { after: 120 }, children: [] })];
}

const BR = () => new Paragraph({ children: [new PageBreak()] });
const EMPTY = (n = 1) => Array.from({ length: n }, () => new Paragraph({ spacing: sp, children: [new TextRun({ text: '', font: FONT, size: SZ })] }));

module.exports = { d, runs, P, LI, H1, H2, EQN, eqNo, TABLE, tbNo, FIG, fgNo, CODE, CODEBOX, BR, EMPTY,
  defRefs, REFS, ORDER, citeNum, FONT, SZ, IND, TEXT_W };
