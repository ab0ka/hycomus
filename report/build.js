const fs = require('fs');
const L = require('./lib');
const { d, FONT, SZ } = L;
const { Document, Packer, Paragraph, TextRun, AlignmentType, Footer, PageNumber, LineRuleType } = d;
L.defRefs(require('./refs'));
const F = require('./front');
const ch1 = require('./ch1'), ch2 = require('./ch2'), ch3 = require('./ch3');
const B = require('./back');

const cm = v => Math.round(v * 567);
const page = { size: { width: 11906, height: 16838 }, margin: { top: cm(2), bottom: cm(2), left: cm(3), right: cm(1), footer: cm(1) } };

const front = [...F.titlePage(), ...F.taskPage()];
const body = [
  ...F.contents(), ...F.abbreviations(), ...F.intro(),
  ...ch1(), ...ch2(), ...ch3(),
  ...B.conclusion(), ...B.references(), ...B.appendices(),
];

const doc = new Document({
  creator: 'Сәбит Абзал', title: F.TOPIC, description: 'Терең оқыту пәні бойынша курстық жұмыс',
  features: { updateFields: true },
  styles: {
    default: { document: { run: { font: FONT, size: SZ }, paragraph: { spacing: { line: 240 } } } },
    paragraphStyles: [
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: SZ, bold: true, color: '000000' },
        paragraph: { spacing: { before: 0, after: 280 }, keepNext: true, outlineLevel: 0, alignment: AlignmentType.CENTER } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: SZ, bold: true, color: '000000' },
        paragraph: { spacing: { before: 280, after: 280 }, keepNext: true, outlineLevel: 1 } },
      { id: 'TOC1', name: 'toc 1', basedOn: 'Normal', next: 'Normal', run: { font: FONT, size: SZ }, paragraph: { spacing: { after: 0 } } },
      { id: 'TOC2', name: 'toc 2', basedOn: 'Normal', next: 'Normal', run: { font: FONT, size: SZ }, paragraph: { spacing: { after: 0 }, indent: { left: 280 } } },
    ],
  },
  sections: [
    { properties: { page }, children: front },
    { properties: { page }, footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
        children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 24 })] })] }) },
      children: body },
  ],
});

const out = process.argv[2];
Packer.toBuffer(doc).then(buf => { fs.writeFileSync(out, buf); console.log('ok', out, buf.length, 'refs', L.ORDER.length, 'unused', Object.keys(L.REFS).filter(k => !L.ORDER.includes(k))); });
