const fs = require('fs');
const L = require('./lib');
const { d, P, H1, H2, TABLE, FIG, CODE, CODEBOX, REFS, ORDER, FONT, SZ, IND } = L;
const { Paragraph, TextRun, AlignmentType } = d;
const ROOT = 'F:/02-Study/курсовой/hycomus/';
const FIGDIR = ROOT + 'figures/report/';

function conclusion() {
  return [
    H1('ҚОРЫТЫНДЫ'),
    P('Курстық жұмыс барысында гибридті сүзгілеу және контентті талдау әдістеріне негізделген HyCoMus музыкалық ұсыныстар жүйесі әзірленіп, бес базалық шешіммен бірдей шартта эксперименттік түрде бағаланды. Қойылған міндеттер бойынша келесі нәтижелер алынды.'),
    P('1. Ұсыныс жүйелерінің теориясы мен әдебиеті талданып, он бір тәсіл салыстырылды және қос тармақты гибридтің таңдалуы негізделді.'),
    P('2. Last.fm-2k жиыны зерттелді (сиректік 99,72 %, танымал 5 % орындаушы әрекеттесудің 58,9 %-ын жинайды); деректің ағып кетуін болдырмайтын өңдеу құбыры, leave-one-out бөлу және 10 %-дық суық жиын жобаланды.'),
    P('3. Бес базалық шешім (Popularity, ItemKNN, Item2Vec, BPR-MF, LightGCN) іске асырылды.'),
    P('4. HyCoMus архитектурасы жобаланды: CF эмбеддингтері мен MLP энкодері назар аудару блогымен біріктіріледі, жаңа объектіде CF векторы нөлге теңестіріледі, энкодер InfoNCE арқылы алдын ала оқытылады; оқытудағы екі ақау (кіші инициализация, BatchNorm арқылы ағып кету) жойылды.'),
    P('5. Оқыту тек валидация бойынша бақыланды, тест тек қорытынды бағалауға қолданылды; конфигурациялар, орта, seed және уақыт тіркелді.'),
    P('6. Суық жиында HyCoMus NDCG@10 = 0,150 көрсетті (ең жақсы базалық шешімнен 5,5 есе, кездейсоқ деңгейден 9,4 есе жоғары); жалпы тестте ItemKNN мен BPR-MF-тен 18,4 %-ға төмен, бірақ LightGCN-нан жоғары және каталогты BPR-MF-тен 1,6 есе кеңірек қамтиды. Абляция attention суық сапаны 34 %-ға, CF тармағы 27 %-ға арттыратынын, ал SSL ымыраның негізгі көзі екенін көрсетті.'),
    P('7. FastAPI сервисі (бір сұранысқа ≈ 11 мс), Docker образы және екі тілді веб-платформа әзірленіп, жарияланды.'),
    P('8. Шектеулер (бір seed, уақыт белгілері мен суық валидацияның жоқтығы) және этикалық тәуекелдер тұжырымдалды.'),
    P('Осылайша жұмыстың мақсаты орындалды: гипотеза суық бастауда расталды, кіріспедегі табыс критерийі сақталды. Практикалық құндылығы – тарихы жоқ жаңа орындаушыларды аудиторияға шығаратын, қарапайым жабдықта оқытылатын ұсыныс модулі.'),
    P('**Әрі қарай дамыту бағыттары:** суық объектілерден жеке валидациялық жиын құру; DropoutNet тәсілімен CF векторын кездейсоқ «өшіріп» оқыту; контенттік векторлардың анизотропиясын азайту; аудиоэнкодер қосу; уақыт белгілері бар деректерде тізбектік attention қолдану; нәтижелерді бірнеше seed бойынша қайталау.'),
  ];
}

function references() {
  const out = [H1('ПАЙДАЛАНЫЛҒАН ДЕРЕК КӨЗДЕРІНІҢ ТІЗІМІ')];
  ORDER.forEach((k, n) => out.push(new Paragraph({
    alignment: AlignmentType.JUSTIFIED, indent: { firstLine: IND }, spacing: { line: 240 },
    children: [new TextRun({ text: `${n + 1}. ${REFS[k]}`, font: FONT, size: SZ })],
  })));
  return out;
}

function appHead(letter, title) {
  return [
    new Paragraph({ pageBreakBefore: true, alignment: AlignmentType.RIGHT, spacing: { after: 120 },
      children: [new TextRun({ text: `${letter} қосымшасы`, font: FONT, size: SZ, bold: true })] }),
    new Paragraph({ heading: d.HeadingLevel.HEADING_2, alignment: AlignmentType.CENTER, spacing: { after: 240 }, keepNext: true,
      children: [new TextRun({ text: title, font: FONT, size: SZ, bold: true })] }),
  ];
}

function appendices() {
  const reg = [
    ['ID', 'Модель', 'Дерек нұсқасы', 'Негізгі гиперпараметрлер', 'Seed', 'NDCG@10 (жалпы / суық)', 'Уақыт, с', 'Ескерту'],
    ['E01', 'Popularity', 'v1', '—', '42', '0,0474 / 0,0159', '<1', 'Э1'],
    ['E02', 'ItemKNN', 'v1', 'topk = 200', '42', '0,1512 / 0,0159', '<1', 'Э1'],
    ['E03', 'Item2Vec', 'v1', 'd = 64; 5 эпоха; n_neg = 5', '42', '0,0488 / 0,0273', '26', 'Э1'],
    ['E04', 'BPR-MF', 'v1', 'lr = 1e-3; batch = 1024; d = 64', '42', '0,1508 / 0,0159', '113', 'Э1, 60 эпоха'],
    ['E05', 'LightGCN', 'v1', 'lr = 1e-3; batch = 1024; 3 қабат', '42', '0,1141 / 0,0159', '663', 'Э1, 60 эпоха'],
    ['E06', 'HyCoMus', 'v1', 'lr = 1e-3; batch = 1024; d = 64; BPR; SSL 20', '42', '0,1231 / 0,1501', '379', 'Э2, негізгі'],
    ['E07', 'HyCoMus-BCE', 'v1', 'loss = BCE', '42', '0,1372 / 0,1302', '466', 'Э3'],
    ['E08', 'HyCoMus-CFonly', 'v1', 'use_content = false', '42', '0,1267 / 0,0048', '77', 'Э4'],
    ['E09', 'HyCoMus-ContentOnly', 'v1', 'use_cf = false', '42', '0,1453 / 0,1178', '479', 'Э4'],
    ['E10', 'HyCoMus-Concat', 'v1', 'fusion = concat', '42', '0,1323 / 0,1116', '285', 'Э4'],
    ['E11', 'HyCoMus-noSSL', 'v1', 'ssl_epochs = 0', '42', '0,1439 / 0,1244', '578', 'Э4'],
    ['E12', 'HyCoMus-d32', 'v1', 'd = 32', '42', '0,1381 / 0,1076', '440', 'Э6'],
    ['E13', 'HyCoMus-d128', 'v1', 'd = 128', '42', '0,1492 / 0,1258', '1178', 'Э6'],
    ['E14', 'HyCoMus-tuned', 'v1', 'd = 128; ssl_epochs = 0', '42', '0,1286 / 0,1663', '475', 'Э7, қосымша'],
  ];
  const tree = `hycomus/
├── README.md                 жоба сипаттамасы, орнату, іске қосу
├── requirements.txt          тәуелділіктер
├── Dockerfile                сервистің Docker образы
├── configs/                  baseline.yaml, hybrid.yaml
├── data/raw/                 Last.fm-2k (алғаш іске қосқанда жүктеледі)
├── src/
│   ├── data_loader.py        жүктеу, сүзу, бөлу, белгілер
│   ├── metrics.py            HR, NDCG, MRR, Coverage, Novelty
│   ├── train.py              оқыту, SSL, бағалау
│   └── models/
│       ├── baselines.py      Popularity, ItemKNN, Item2Vec
│       └── neural.py         BPR-MF, LightGCN, HyCoMus, шығындар
├── api/main.py               FastAPI сервисі
├── api/static/               веб-платформа (index.html, demo.js)
├── run_experiments.py        Э1–Э6 эксперименттері
├── export_demo.py            платформаның офлайн деректері
├── make_report_figures.py    есептің суреттері
├── report_analysis.py        қателер талдауы
├── results/                  JSON нәтижелер, логтар, салмақтар
└── figures/                  суреттер`;
  const run = `python -m venv .venv && .venv\\Scripts\\activate
pip install -r requirements.txt
python run_experiments.py              # барлық эксперименттер
python run_experiments.py --quick      # жылдам тексеру
python report_analysis.py .            # қателер талдауы (JSON)
python make_report_figures.py results/report_analysis.json
uvicorn api.main:app --port 8000       # сервис: http://localhost:8000
docker build -t hycomus . && docker run -p 8000:8000 hycomus`;
  const neural = fs.readFileSync(ROOT + 'src/models/neural.py', 'utf8');
  const a = neural.indexOf('class ContentEncoder'); const b = neural.indexOf('# ---', neural.indexOf('class HyCoMus'));
  const lossA = neural.indexOf('def bpr_loss');
  const train = fs.readFileSync(ROOT + 'src/train.py', 'utf8');
  const ta = train.indexOf('def pretrain_content'); const tb = train.indexOf('# ----', ta);
  const metrics = fs.readFileSync(ROOT + 'src/metrics.py', 'utf8');
  const cfg = fs.readFileSync(ROOT + 'configs/hybrid.yaml', 'utf8');
  const req = fs.readFileSync(ROOT + 'requirements.txt', 'utf8');

  return [
    H1('ҚОСЫМШАЛАР'),
    P('А қосымшасы – Репозиторий құрылымы, іске қосу нұсқаулығы және эксперименттерді тіркеу кестесі.', { firstLine: 0 }),
    P('Ә қосымшасы – HyCoMus моделінің, оқыту циклінің және метрикалардың бастапқы коды.', { firstLine: 0 }),
    P('Б қосымшасы – Конфигурация файлы және тәуелділіктер тізімі.', { firstLine: 0 }),
    P('В қосымшасы – Веб-платформаның интерфейс суреттері.', { firstLine: 0 }),
    P('Генеративті жасанды интеллект құралдарын пайдалану туралы мәлімдеме – қосымшалардан кейін.', { firstLine: 0 }),

    ...appHead('А', 'Репозиторий құрылымы, іске қосу нұсқаулығы және эксперименттерді тіркеу кестесі'),
    P('**А.1 Репозиторий құрылымы**', { firstLine: 0 }),
    ...CODEBOX(tree, 18),
    P('**А.2 Ортаны орнату және іске қосу**', { firstLine: 0 }),
    ...CODEBOX(run, 18),
    P('Веб-платформаның жарияланған нұсқасы: https://hycomus-web.vercel.app. Деректер жиыны лицензия талаптарына сай репозиторийге қосылмайды, ол бағдарламаны алғаш іске қосқанда GroupLens сайтынан автоматты түрде жүктеледі.', { firstLine: 0 }),
    P('**А.3 Эксперименттерді тіркеу кестесі**', { firstLine: 0, spacing: { before: 120 } }),
    ...TABLE('Эксперименттерді тіркеу кестесі (тест, толық каталог)', reg, [0.45, 1.25, 0.55, 2.0, 0.45, 1.15, 0.55, 0.9], { size: 18, label: 'А.1', center: [0, 2, 4, 5, 6] }),
    P('Барлық эксперименттер: дерек нұсқасы v1 – Last.fm-2k, 5/3-core, leave-one-out, 10 % суық объект (seed = 42); орта – 6-кесте; конфигурациялар results/<атауы>_seed42.json файлдарында толық сақталған.', { firstLine: 0 }),

    ...appHead('Ә', 'HyCoMus моделінің, оқыту циклінің және метрикалардың бастапқы коды'),
    P('**Ә.1 src/models/neural.py – контенттік энкодер және HyCoMus моделі**', { firstLine: 0 }),
    ...CODE(neural.slice(a, b).trimEnd(), 16),
    P('**Ә.2 src/models/neural.py – шығын функциялары және аугментация**', { firstLine: 0, spacing: { before: 160 } }),
    ...CODE(neural.slice(lossA).trimEnd(), 16),
    P('**Ә.3 src/train.py – SSL алдын ала оқыту және негізгі оқыту циклі**', { firstLine: 0, spacing: { before: 160 } }),
    ...CODE(train.slice(ta, tb).trimEnd(), 16),
    P('**Ә.4 src/metrics.py – бағалау метрикалары**', { firstLine: 0, spacing: { before: 160 } }),
    ...CODE(metrics.trimEnd(), 16),

    ...appHead('Б', 'Конфигурация файлы және тәуелділіктер тізімі'),
    P('**Б.1 configs/hybrid.yaml**', { firstLine: 0 }),
    ...CODEBOX(cfg.trimEnd(), 18),
    P('**Б.2 requirements.txt**', { firstLine: 0 }),
    ...CODEBOX(req.trimEnd(), 18),

    ...appHead('В', 'Веб-платформаның интерфейс суреттері'),
    ...FIG(FIGDIR + 'web_listen.png', '«Тыңдау» бөлімі: пайдаланушыны таңдау және оған жасалған ұсыныстар', 15, { label: 'В.1' }),
    ...FIG(FIGDIR + 'web_idea.png', '«Идея» бөлімі: мәселе, шешім және гипотеза', 15, { label: 'В.2' }),
    ...FIG(FIGDIR + 'web_model.png', '«Модель» бөлімі: интерактивті архитектура және «суық объект» режимі', 15, { label: 'В.3' }),
    ...FIG(FIGDIR + 'web_results.png', '«Нәтижелер» бөлімі: суық бастау жиыны бойынша модельдер чарты', 15, { label: 'В.4' }),

    new Paragraph({ pageBreakBefore: true, alignment: AlignmentType.CENTER, spacing: { after: 240 },
      children: [new TextRun({ text: 'Генеративті жасанды интеллект құралдарын пайдалану туралы мәлімдеме', font: FONT, size: SZ, bold: true })] }),
    P('Жұмысты дайындау барысында генеративті жасанды интеллект құралы (Claude, Anthropic) көмекші рөлде пайдаланылды: бағдарлама кодының жекелеген фрагменттерін жазу және ретке келтіру, веб-платформаның интерфейсін әзірлеу, мәтінді редакциялау және әдебиет көздерін ресімдеу. Зерттеу қойылымы, деректер мен әдістерді таңдау, эксперименттерді жүргізу және нәтижелерді түсіндіру автордың бақылауымен орындалды. Жұмыстағы барлық сандық нәтижелер бағдарламаны нақты іске қосу арқылы алынған және results/ каталогындағы файлдармен тексеріледі. Автор ұсынылған кодтың жұмысына, есептеулерге және мәтіндегі тұжырымдарға толық жауапты.'),
  ];
}

module.exports = { conclusion, references, appendices };
