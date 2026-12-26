# Sources

regllm reads regulation through source adapters (`regllm/sources/`). Each one
returns `Provision` rows with a citation, the source URL, an attribution string
in `source_licence` and, for fetched text, the retrieval date.

Pick a source with `--source NAME` on `regllm fetch` (writes
`<out>/<name>.jsonl`, which `regllm build <out>` reads) or directly on
`regllm build`. `regllm fetch --help` lists every flag.
If `<out>/<source>.jsonl` already exists, `fetch` stops: pass `--overwrite` to replace it, or
use a different `-o` folder to keep both.

## At a glance

| Source (`--source`) | Covers | Position | Attribution written to `source_licence` | Limits regllm enforces |
| --- | --- | --- | --- | --- |
| `ecfr` | US Code of Federal Regulations (SEC rules are in 17 CFR, plus CFTC, CFPB, FinCEN and others) | `ships`: US government work, public domain | Source: Electronic Code of Federal Regulations (eCFR), ecfr.gov, current as of {date}. US Government work, public domain; not the official legal edition. | 1 request per second; backs off on HTTP 429/503 using `Retry-After` |
| `eurlex` | EU regulations and directives by CELEX number, via the Publications Office CELLAR | `ships`: reuse allowed under Commission Decision 2011/833/EU | © European Union, https://eur-lex.europa.eu. Re-used under Commission Decision 2011/833/EU; excerpted and reformatted by regllm. Only the Official Journal is authentic. | 1 request per second; backs off on 429/503 |
| `uk-legislation` | UK Acts and statutory instruments on legislation.gov.uk | `ships`: Open Government Licence v3.0 | Contains public sector information licensed under the Open Government Licence v3.0. | 5 second crawl delay by default (robots.txt); never faster than 1,500 requests per 5 minutes |
| `fca` | FCA Handbook rules and guidance | `user-files`: the Handbook site's terms forbid bots and republication; regllm never fetches it | FCA Handbook material © Financial Conduct Authority; supplied by the user. Check the FCA Handbook terms before redistributing. | No network access at all; the CLI warns that output must not be redistributed without checking the FCA terms |
| `sg-statutes` | Singapore Acts on Singapore Statutes Online (sso.agc.gov.sg) | `ships`, with conditions set by the Attorney-General's Chambers | © Government of Singapore, reproduced with the permission of the Attorney-General's Chambers. Unofficial text from Singapore Statutes Online; check https://sso.agc.gov.sg for the latest version. | Fetches only between 03:00 and 07:00 Singapore Time and refuses otherwise; a saved local copy (`--path`) can be read at any time |
| `mas` | MAS notices and guidelines | `user-files`: MAS terms forbid redistribution; regllm never fetches them | MAS material © Monetary Authority of Singapore; supplied by the user. Do not redistribute without MAS permission. | No network access at all; the CLI warns that output must not be redistributed without MAS permission |
| `lexcore` | lexcore's pinned corpus (US, EU, UK, Japan, Canada, Australia, Hong Kong), from a local checkout | Per document: `ships` for `public-domain`, `OGL-3.0`, `EUR-Lex-reuse`, `PDL-1.0` and `CC-BY-4.0`; `user-files` for any other licence | The manifest's `attribution` for each document | No network access; every row's hash must match its lexcore pin |
| `india-code` | Sections of Indian central Acts on India Code | `fetch-for-user`: the portal forbids copying and systematic extraction without permission | IndiaCode Portal, Legislative Department, Ministry of Law and Justice, Government of India, {url}. Fetched for the user's own use; ... | One Act per run; one request every 2 seconds |
| `sebi`, `rbi`, `ifsca` | SEBI, RBI and IFSCA regulations, directions and circulars | `user-files`: SEBI needs permission, RBI blocks honest bots (and allows only unmodified quotes), IFSCA reserves all rights | e.g. Source: Reserve Bank of India, {url}. Reproduced without modification. | No network access at all |
| `br-planalto` | Brazilian laws and decrees on planalto.gov.br | `ships`: official acts are not protected (Lei 9.610/1998, art. 8, IV) | Fonte: Planalto – Presidência da República, {url}. Texto não substitui o publicado no DOU. | Pages you name only; one request every 2 seconds |
| `br-bcb` | Banco Central do Brasil normativos (Resolução BCB, Resolução CMN, Circular, ...) | `ships` (art. 8, IV) | Fonte: Banco Central do Brasil, {url}. Texto não substitui o publicado no DOU. | One request per normativo, at most one a second |
| `br-cvm` | CVM resolutions, from your files | `ships` (art. 8, IV) | Fonte: CVM, {url}. Texto não substitui o publicado no DOU. | No network access; convert CVM PDFs to text yourself |
| `jp-egov` | Japanese laws and orders via the e-Gov law API v2 | `ships`: laws are not protected (Copyright Act art. 13); e-Gov content under PDL 1.0 | 出典：e-Gov法令検索（デジタル庁）、公共データ利用規約（第1.0版）、regllmが加工 | At most one request a second |
| `jp-fsa` | FSA notices and supervisory guidelines, from your files | `ships`: art. 13 and the FSA's PDL 1.0-based terms | 出典：金融庁ウェブサイト（{url}）を加工して作成 | No network access |
| `jp-jlt` | Japanese Law Translation (English), from your files | `user-files`, labelled unofficial translation | Source: Japanese Law Translation Database System (Ministry of Justice), {url}, PDL1.0 (edited). Unofficial translation: ... | No network access (the site needs an interactive session) |
| `au-frl` | Australian Commonwealth Acts, and instruments drafted in numbered sections, on the Federal Register of Legislation | `ships`: CC BY 4.0 | Based on content from the Federal Register of Legislation at {download date}. For the latest information on Australian Government law please go to https://www.legislation.gov.au. Licensed under CC BY 4.0. | Two API requests per title, at most one a second; 10 second crawl delay for www.legislation.gov.au (not contacted today); never `/assets/` (robots.txt); backs off on 429/503 |
| `uae-federal` | UAE federal laws and decree-laws, from your files | `user-files`; `ships` with `--law-text-ships` | {instrument}, unofficial English translation via uaelegislation.gov.ae; the Arabic text prevails. | No network access (the portal blocks automated clients) |
| `cbuae` | Central Bank of the UAE Rulebook, from your files | `user-files` | Source: Central Bank of the UAE Rulebook (rulebook.centralbank.ae), ...; the official text is in the UAE Official Gazette. ... | No network access (the site refuses automated access) |
| `uae-cma` | UAE Capital Market Authority (formerly SCA) pages | `fetch-for-user` | Source: UAE Capital Market Authority (uaecma.gov.ae), {url}. The official version is the signed original. ... | uaecma.gov.ae pages you name; never `/cp/` (robots.txt); one request every 3 seconds |
| `vara` | Dubai VARA rulebooks (rulebooks.vara.ae) | `fetch-for-user`: personal, non-commercial copies only | Source: Dubai Virtual Assets Regulatory Authority (VARA) Rulebooks, {url}. ... | Pages you name; robots.txt paths refused; one request every 3 seconds |
| `dfsa`, `difc`, `adgm` | DFSA Rulebook, DIFC laws, ADGM / FSRA rulebook, from your files | `user-files` | © Dubai Financial Services Authority. ... / {instrument}, difc.com. ... / © Abu Dhabi Global Market. ... | No network access |
| `ksa-boe` | Saudi laws (Bureau of Experts), from your files | `user-files`; `ships` with `--law-text-ships` | {instrument}; Bureau of Experts at the Council of Ministers, unofficial translation; the governing text is the Arabic text. | No network access |
| `sama` | SAMA Rulebook, from your files | `user-files` | Source: Saudi Central Bank (SAMA), www.sama.gov.sa, {url}. ... | No network access (robots.txt bars all crawlers) |
| `ksa-cma` | Saudi Capital Market Authority pages | `fetch-for-user` | © The Capital Market Authority. Source: {url}. ... | cma.gov.sa HTML pages you name; PDFs refused; one request every 3 seconds |

Text ending in "..." above is abbreviated; the full strings are in each
adapter module (`regllm/sources/india.py`, `brazil.py`, `japan.py`, `uae.py`,
`saudi.py`).

## Redistribution positions

Every provision carries a `position`, one of the three in
[legal-positions.md](legal-positions.md): `ships` (the text may be
redistributed with its attribution), `fetch-for-user` (fetched for your own
use) or `user-files` (read from copies you obtained yourself). This is our
reading of each source's terms, not legal advice.

- Each record takes the most restrictive position of the provisions it cites,
  stored in `metadata.position`.
- `regllm stats` counts records by position (`by_position`).
- `regllm build` and `regllm export` print one warning when any record is not
  `ships`: "for use inside your firm only, see docs/legal-positions.md".
- Provisions read from your own files with no `position` field (and records
  without one) are treated as `user-files`, the most restrictive position.
  Add `position: ships` to the front matter only when the source allows it.

## Network settings

All network sources send a `User-Agent` that identifies regllm; set your own
with `--user-agent`. regllm never contacts sec.gov.

Behind a corporate proxy or TLS-inspecting gateway, the standard variables
work as for other tools: `HTTPS_PROXY`, `HTTP_PROXY` and `NO_PROXY` (upper or
lower case) select the proxy, and `SSL_CERT_FILE` / `SSL_CERT_DIR` point at
your firm's CA bundle (`REQUESTS_CA_BUNDLE` is accepted as a fallback for
`SSL_CERT_FILE`). A CA path that does not exist is reported as an error rather
than ignored.

## Offline and air-gapped use

`--offline` (or `REGLLM_OFFLINE=1`) makes regllm refuse every network request.
`REGLLM_OFFLINE` accepts `1`, `true`, `yes` and `on` for offline mode;
`0`, `false`, `no`, `off`, an empty value or an unset variable mean online.
Values are case-insensitive and surrounding whitespace is ignored. Any other
value is an error before a network source starts.

Everything can then run from local files:

- `regllm build DIR` reads provision files, including the `<source>.jsonl`
  written by `regllm fetch` on a connected machine.
- `--path` reads raw files saved earlier: eCFR full-text XML (`--source ecfr
  --path FILE_OR_DIR --date YYYY-MM-DD`, optionally filtered with `--select`),
  CELLAR XHTML (`--source eurlex --path FILE --celex CELEX`, or a directory of
  `<CELEX>.xhtml` files), legislation.gov.uk `data.xml` (`--source
  uk-legislation --path FILE_OR_DIR`) and saved SSO pages (`--source
  sg-statutes --act SFA2001 --path FILE`).
- `india-code`, `jp-egov` and `br-bcb` read the JSON responses they would
  fetch (save them from the API URLs in the sections below); `br-planalto`,
  `uae-cma`, `vara` and `ksa-cma` read saved HTML pages.
- `au-frl` has no `--path`: fetch on a connected machine and build from the
  JSONL it writes.
- `lexcore`, `fca`, `mas`, `sebi`, `rbi`, `ifsca`, `br-cvm`, `jp-fsa`, `jp-jlt`,
  `uae-federal`, `cbuae`, `dfsa`, `difc`, `adgm`, `ksa-boe` and `sama` only
  ever read local files.

Provisions read from saved files have no `retrieved_at`, since regllm did not
fetch them.

## eCFR (`ecfr`)

```sh
regllm fetch --source ecfr --select title=17,part=240,section=240.10b-5 -o corpus/
regllm fetch --source ecfr --select title=31,part=1010 -o corpus/          # a whole part
regllm fetch --source ecfr --select title=12,section=1005.2 --date 2026-07-01 -o corpus/
```

- `--select title=N,part=P[,section=S][,regulator=NAME]`, repeatable. `part`
  may be left out when `section` is given; whole titles are refused because
  they are too large for one request.
- The point-in-time date defaults to the title's `up_to_date_as_of` date from
  `/api/versioner/v1/titles.json`; `--date` overrides it.
- Text comes from `/api/versioner/v1/full/{date}/title-{N}.xml`. That endpoint
  answers HTTP 406 unless the request accepts gzip, so regllm always sends
  `Accept-Encoding: gzip` and decodes the response.
- Provision ids are the eCFR citation (`17 CFR 240.10b-5`). Section authority
  and source notes are left out of the text; reserved sections are skipped;
  tables (`GPOTABLE`) are not converted.
- The regulator is inferred from the title and part (17 CFR 200-299 is SEC,
  12 CFR 1000-1099 is CFPB, 31 CFR 1000-1099 is FinCEN, ...). Pass
  `regulator=` to override.

## EUR-Lex via CELLAR (`eurlex`)

```sh
regllm fetch --source eurlex --celex DORA -o corpus/
regllm fetch --source eurlex --celex 32014R0600 --articles 2,3 -o corpus/
```

- `--celex` takes a CELEX number or a shortcut: `DORA` (32022R2554),
  `MIFID2` (32014L0065), `MIFIR` (32014R0600), `AIACT` (32024R1689).
- regllm requests `http://publications.europa.eu/resource/celex/{CELEX}` with
  `Accept: application/xhtml+xml` and `Accept-Language: eng` and follows the
  303 redirect. It does not use the EUR-Lex SOAP web service, which needs
  registration.
- This returns the act as published in the Official Journal, not a
  consolidated version with later amendments.
- Every article becomes a provision; an article with numbered paragraphs
  becomes one provision per paragraph, cited as
  `Regulation (EU) 2022/2554, Article 6(1)`. Points (a), (b), ... stay inside
  their paragraph. Recitals, annexes and footnotes are left out.

## legislation.gov.uk (`uk-legislation`)

```sh
regllm fetch --source uk-legislation \
  --url https://www.legislation.gov.uk/ukpga/2000/8/section/19 -o corpus/
regllm fetch --source uk-legislation \
  --url https://www.legislation.gov.uk/ukpga/2000/8/part/II -o corpus/
```

- Give ordinary page URLs; regllm appends `/data.xml` and parses each section
  (or regulation / article) into a provision cited as
  `Financial Services and Markets Act 2000, section 19`.
- Editorial commentary (amendment annotations) is left out of the text.
- `--crawl-delay` changes the wait between requests (default 5 seconds); it
  cannot go below 0.2 seconds, which is 1,500 requests per 5 minutes.

## FCA Handbook (`fca`), user-supplied only

```sh
regllm build --source fca --path my-handbook-export/ -o out/
```

- Put the Handbook text you have obtained yourself in `.txt`, `.md` or `.html`
  files. regllm splits it at lines that start with a reference such as
  `SYSC 6.1.1R` or `COBS 4.2.1 G`; the text runs to the next reference.
- The suffix sets the type in the title: R rule, G guidance, D direction,
  E evidential provision.
- `text_ref` records which file each provision came from.

## Singapore Statutes Online (`sg-statutes`)

```sh
regllm fetch --source sg-statutes --act SFA2001 -o corpus/          # 03:00-07:00 SGT only
regllm fetch --source sg-statutes --act SFA2001 --path sfa.html -o corpus/
```

- `--act` is the code in the SSO URL (`SFA2001`, `FAA2001`, `PSA2019`,
  `BA1970`, `MASA1970`, `IA1966` have built-in titles; `--instrument` sets the
  title for any other Act).
- Outside 03:00-07:00 Singapore Time the adapter refuses to fetch and asks for
  a local copy. A copy you saved yourself (`--path`, an `.html` file or a
  directory of them) is read at any time.
- Sections are found by SSO's markup: headings with class `prov1Hdr` and an id
  `pr<number>-`. Part headings and amendment notes are left out. If a saved
  page holds only part of an Act, only those sections are produced.
- The parser was tested against a reconstruction of SSO markup. During
  development SSO refused requests from the test machine with HTTP 403, so the
  live fetch path has not been verified end to end.

## lexcore pinned corpus (`lexcore`), local files

```sh
git clone --depth 1 https://github.com/esploro-group/lexcore
regllm fetch --source lexcore --path lexcore/corpus -o out/lexcore
regllm build out/lexcore -o out/lexcore-records
```

- `--path` is a lexcore `corpus/` directory (or carveout's
  `vendor/lexcore/corpus/`, or a lexcore checkout root). regllm reads
  `MANIFEST.json` (schema `lexcore-corpus-manifest/1`) and the JSONL file of
  each document it lists. Nothing is fetched.
- Each row becomes a provision: lexcore's `id` is kept exactly as the
  `provision_id` (so records join back to lexcore and carveout), `doc` is the
  instrument, `heading` the title (the `id` when the heading is empty), and the
  manifest's `attribution` goes into `source_licence`.
- Jurisdiction comes from lexcore's `source`: `ecfr` and `uscode` are US,
  `eurlex` EU, `legislation-uk` UK, `egov` JP, `justice-ca` CA,
  `legislation-au` AU and `hkel` HK. The regulator is inferred from the CFR
  title and part for `ecfr` (as for the `ecfr` source) and from the document
  type for `legislation-uk`; other sources get the body that enacts the Acts
  lexcore pins (US Congress, European Union, National Diet of Japan,
  Parliament of Canada, Parliament of Australia, Legislative Council of Hong
  Kong).
- `language` is the manifest's `lang` cut to two letters (`zh-Hant` becomes
  `zh`); `translation` is true when the manifest says the document is not
  authoritative.
- `position` is `ships` only for the licences [legal-positions.md](legal-positions.md)
  already ships (`public-domain`, `OGL-3.0`, `EUR-Lex-reuse`, `PDL-1.0`,
  `CC-BY-4.0`). Any other licence (for example `OGL-Canada-2.0` or
  `DATA.GOV.HK-terms`) stays `user-files` until legal-positions.md covers it.
- Heading-only rows (empty `text`) and documents or rows with
  `store_text: false` are skipped.
- **Hashes.** regllm's provenance hash NFC-normalises the text and adds a
  `sha256:` prefix; lexcore's does neither. regllm refuses a row, naming the
  provision, unless `sha256:` plus lexcore's `sha256` equals regllm's hash of
  the text. So every record's provenance is the lexcore pin, and edited text
  (or text lexcore did not store in NFC form) is never read silently.

## MAS notices and guidelines (`mas`), user-supplied only

```sh
regllm build --source mas --path my-mas-notices/ --instrument "MAS Notice 626" -o out/
```

- Put the notices or guidelines you have obtained yourself in `.txt`, `.md`
  or `.html` files. regllm splits them at numbered paragraphs at the start of a
  line (`2`, `4.1`, `6.3.2`) and cites them as `MAS Notice 626, paragraph 4.1`.
- Without `--instrument`, the name is taken from the first line that names a
  notice or guidelines, else from the file name. Bare headings (fewer than four
  words) are skipped.

## Languages

Every provision from these adapters records its `language` (ISO 639-1:
`en`, `ar`, `pt`, `ja`) and whether its text is a `translation` of an
authoritative text in another language. Records built from them carry both
in `metadata`. Text is stored as UTF-8 in Unicode NFC form, and provenance
hashes ignore the normalisation form.

- For user files, regllm detects Arabic and Japanese from the script; Latin
  text is taken to be English (Portuguese for `br-*`). Pass `--language` when
  that is wrong.
- Arabic is authoritative for UAE federal law, the Central Bank, the Capital
  Market Authority, VARA and all Saudi sources, so English text from them is
  recorded as `translation: true`. English is authoritative in the DIFC and
  ADGM (and for the DFSA). For Japan only the Japanese text has legal effect,
  so Japanese Law Translation texts are translations.
- Sentence splitting and word tokens work in all four languages. The
  definition and yes/no compliance-check templates rely on English patterns
  ("means", "shall", "must"), so they produce nothing for Arabic, Portuguese
  or Japanese text; the requirement and comparison templates quote the
  provision's sentences under an English question.

## Converting PDFs to text

Several regulators (CVM, the UAE and Saudi capital market authorities, SAMA,
the Central Bank of the UAE) publish rules mainly as PDFs. regllm has no PDF
dependency and refuses `.pdf` input. Convert the file yourself and check the
result before using it:

```sh
pdftotext -layout rules.pdf rules.txt          # poppler-utils
regllm build --source ksa-cma --path rules.txt --instrument "Capital Market Institutions Regulations" -o out/
```

Any tool that keeps one heading per line works (saving as text from a PDF
reader, or copying from the regulator's HTML page). Remove running headers and
page numbers if they land between an article heading and its text.

## India

### India Code (`india-code`), fetched for your own use

```sh
regllm fetch --source india-code --act "The Securities and Exchange Board of India Act, 1992" -o corpus/
regllm fetch --source india-code --act AC_CEN_2_11_00014_199215_1517807319932 -o corpus/
```

- India Code runs DSpace. Each section of an Act is an item in the `SECTION`
  collection; regllm asks the discovery API
  (`/server/api/discover/search/objects?query=dc.identifier.act_name:"..." AND
  dc.identifier.collection:SECTION`) 100 items at a time and orders them by
  `dc.identifier.order_number`.
- Provisions are cited as `The Securities and Exchange Board of India Act,
  1992, section 15D`; the text is `dc.identifier.section_page_note` without
  footnote markers. Amendment brackets (`[...]`) stay as displayed.
- The portal forbids copying and systematic extraction without written
  permission, so each run fetches one Act on your request, one request every
  2 seconds, and output is for use inside your firm.
- Verified live in December 2026 (91 sections of the SEBI Act).

### SEBI, RBI, IFSCA (`sebi`, `rbi`, `ifsca`), your files only

```sh
regllm build --source rbi --path master-direction.txt --url https://www.rbi.org.in/... -o out/
```

- regllm splits the text at numbered paragraphs (`1`, `2.1`) and cites
  `<instrument>, paragraph 2.1`, or `regulation 2` when the instrument is a
  set of Regulations. The instrument is detected from the first lines
  (`Securities and Exchange Board of India (...) Regulations, 2015`,
  `Master Direction - ...`) or given with `--instrument`.
- `--url` records the page you copied from in the attribution. RBI allows
  only exact, unmodified quotes with credit; do not edit the text you supply.

## Brazil

All three sources ship text: laws, decrees, regulations and other official
acts are not protected (Lei 9.610/1998, art. 8, IV). Every provision is one
artigo, cited like `Lei nº 9.613, de 3 de março de 1998, art. 11`; its
paragraphs (§, Parágrafo único), incisos and alíneas stay in the text, one
per line. regllm leaves out struck-through (superseded) wording, notes such
as `(Redação dada pela Lei nº ...)`, revoked or vetoed provisions, chapter
and section headings and the signature block. Articles of an annex are cited
with it (`..., Anexo, art. 1º`) since their numbering restarts. regllm never
uses LexML's search (`/busca/`), which robots.txt disallows.

### Planalto (`br-planalto`)

```sh
regllm fetch --source br-planalto --url https://www.planalto.gov.br/ccivil_03/leis/l9613.htm -o corpus/
regllm fetch --source br-planalto --path l9613.htm -o corpus/
```

- Pages are usually Windows-1252; regllm decodes them from the declared
  charset. One request every 2 seconds; only planalto.gov.br addresses.
- Not verified live: in December 2026 planalto.gov.br accepted TLS
  connections from the development machine but never answered (with any
  User-Agent). The parser is tested on a made-up page in Planalto's markup.
  If the site does not answer from your network, save the page in a browser
  and use `--path`.

### Banco Central do Brasil (`br-bcb`)

```sh
regllm fetch --source br-bcb --act "Resolução BCB 1" -o corpus/
regllm fetch --source br-bcb --act "Resolução CMN 4893; Circular 3978" -o corpus/
```

- regllm calls
  `https://www.bcb.gov.br/api/conteudo/app/normativos/exibenormativo?p1=<tipo>&p2=<número>`
  (no key) and parses `conteudo[0].Texto`. Acts the Banco Central marks
  revoked or cancelled are refused. The listing endpoint
  (`/api/search/app/normativos/buscanormativos`) also works but regllm does
  not need it.
- Verified live in December 2026 (Resolução BCB nº 1 and Resolução CMN nº
  4.893).

### CVM (`br-cvm`), from your files

```sh
pdftotext -layout resol175consolid.pdf resol175.txt
regllm build --source br-cvm --path resol175.txt --url https://conteudo.cvm.gov.br/... -o out/
```

CVM publishes resolutions as PDFs; see "Converting PDFs to text".

## Japan

### e-Gov law API (`jp-egov`)

```sh
regllm fetch --source jp-egov --act FIEA --articles 24,27-2 -o corpus/
regllm fetch --source jp-egov --act 銀行法 -o corpus/
regllm fetch --source jp-egov --act 421AC0000000059 -o corpus/
```

- `--act` takes an e-Gov law id, a law's exact title (looked up with
  `/api/2/laws?law_title=...`) or a shortcut: `FIEA` (金融商品取引法),
  `BANKING` (銀行法), `PSA` (資金決済に関する法律), `INSURANCE` (保険業法),
  `APTCP` (犯罪による収益の移転防止に関する法律).
- The text comes from `/api/2/law_data/{law_id}?law_full_text_format=json`.
  Each 条 of the main provisions is one provision, cited
  `金融商品取引法第二十四条`, with its caption (見出し) as the title; its 項
  keep their numbers (２, ３) and 号 their kanji numerals, one per line.
  Supplementary provisions (附則) and deleted articles (削除) are left out.
- `--articles` takes the article numbers as e-Gov writes them in `Num`
  (`24`, `27_2` or `27-2` for 第二十七条の二).
- Verified live in December 2026.

### FSA and Japanese Law Translation (`jp-fsa`, `jp-jlt`), from your files

- `jp-fsa` splits 告示 and 府令 at 第N条 and supervisory guidelines at
  section numbers such as `Ⅱ－２－１`. Its position is `ships` (FSA terms
  based on PDL 1.0). Pass `--url` for the page you saved, which goes into the
  attribution.
- `jp-jlt` reads English translations split at `Article N`. Titles end with
  "(unofficial translation)" and provisions are `translation: true`.
- regllm never uses EDINET.

## Australia

### Federal Register of Legislation (`au-frl`)

```sh
regllm fetch --source au-frl --select C2004A00818 -o corpus/                     # latest compilation
regllm fetch --source au-frl --select C2004A00818 --date 2020-01-01 -o corpus/   # in force that day
```

- `--select` takes the title id from the register's URLs
  (`https://www.legislation.gov.au/C2004A00818/latest/text` is the Corporations
  Act 2001), repeatable. The whole title is read; the Corporations Act gives
  4,442 provisions.
- regllm asks the register's OData API
  (`https://api.prod.legislation.gov.au/v1/`, no key) for the latest
  compilation, or the one in force on `--date` (`versions/Find`), and then for
  its EPUB (`documents/find`). `source_url` names the compilation's start date.
  A title that is no longer in force is refused.
- For `--date`, regllm takes the newest rectification of the EPUB when the
  register has corrected a compilation. The reply for the latest compilation
  does not list rectifications, so the original EPUB is read.
- Each section is one provision, cited `Corporations Act 2001 (Cth) s 911A`
  (`reg` in Regulations, `r` in Rules). Its subsections, notes and tables stay
  in the text, one per line; a formula image is replaced by the description the
  register gives it. Schedules are cited `sch 4 cl 1`, or `sch 2 s 90-15` when
  they number sections, and a Part that starts again at 1 is cited with the
  Part (`pt 1.5 s 8`, the small business guide).
- Left out: tables of contents, part headings, the endnotes, and schedules
  without numbered clauses (such as the penalties table in Schedule 3).
- Instruments that do not use the register's section heading style give an
  error, not partial text.
- The attribution is the register's wording for changed content ("Based on
  content from"), because regllm splits the text and normalises whitespace.
- Tested on recorded API replies and the full EPUB of the December 2026
  Corporations Act compilation. No instrument, and no dated EPUB, has been
  tested yet.

## Middle East

Both the UAE and Saudi Arabia exclude official legal texts from copyright, so
the words of a law can be used freely; almost every regulator's portal,
however, restricts reuse or blocks automated access. regllm therefore reads
your own copies for most Gulf sources and never works around a block or a
robots.txt rule.

```sh
# Federal AML law, Arabic and English copies you saved
regllm build --source uae-federal --path aml-law/ --law-text-ships -o out/
# Rules from the DFSA Rulebook you exported
regllm build --source dfsa --path dfsa-gen/ -o out/
# A VARA rulebook section, fetched for your own use
regllm fetch --source vara --url https://rulebooks.vara.ae/rulebook/company-ownership-structure -o corpus/
```

Practical guidance for Gulf firms:

- **Keep Arabic and English pairs together.** Arabic prevails for UAE federal
  and emirate law and for every Saudi source; the English is a translation
  (`translation: true`). Put both versions of a law in the same `--path`
  directory, one file each: each provision gets its own language, and the
  citations differ (`..., Article 5` and `...، المادة (5)`), so both can sit
  in one dataset. Train or evaluate on the Arabic where your model will be
  used for binding interpretation.
- **DIFC and ADGM are English common-law zones.** Their laws and the DFSA and
  FSRA rulebooks are in English, which is the official text there
  (`translation: false`). Rule references such as `GEN 2.2.1` or `COBS 3.1.1`
  are recognised at the start of a line.
- **Federal law text may ship; portal material may not.** Federal Decree-Law
  No. 38 of 2021, Art. 3(2), excludes official documents and their
  translations from protection, and the Saudi Copyright Law (Royal Decree
  M/41) Art. 4 does the same. `--law-text-ships` (only for `uae-federal` and
  `ksa-boe`) marks provisions `ships` and strips portal headings, page
  furniture ("Download", "Print"), amendment notes ("[Amended by ...]",
  "عدلت بموجب ...") and text before the first article. An English sentence
  starting with "Added value", for example, is not an amendment note. It needs
  article headings (`Article (5)`, `المادة (5)`, `المادة الخامسة`). Check the output
  before sharing it: only the law's own words should remain.
- **Regulators' rulebooks stay inside the firm.** The Central Bank of the
  UAE, DFSA, DIFC, ADGM and SAMA forbid reproduction, storage in retrieval
  systems or text mining without written permission; those sources are
  `user-files` and the CLI warns on every build. The UAE Capital Market
  Authority, VARA and the Saudi Capital Market Authority allow viewing or
  in-firm copies, so regllm fetches pages you name (`fetch-for-user`).
- **PDFs.** CBUAE, UAE CMA, Saudi CMA and SAMA documents are mostly PDFs:
  convert them to text first (see above).
- **Arabic headings.** Articles are recognised as `المادة (12)`, `مادة ١٢`,
  `المادة 12 مكرر` and in words from `المادة الأولى` to the nineties
  (`المادة الحادية والعشرون`). Arabic-Indic digits are read as numbers;
  repealed articles (`ملغاة`) are skipped.

### Live checks (December 2026, regllm User-Agent)

| Source | Result |
| --- | --- |
| `vara` | rulebooks.vara.ae answered 200; robots.txt allows rulebook pages. Verified live. |
| `uae-cma` | uaecma.gov.ae answers 200; robots.txt disallows only `/cp/`. Regulation listings load with JavaScript and documents are PDFs, so the HTML parser was tested on made-up pages only. |
| `ksa-cma` | cma.gov.sa answers 200 and serves PDFs; robots.txt disallows nothing. HTML parsing tested on made-up pages only. |
| `uae-federal`, `cbuae`, `adgm`, `difc` | Research checks found them blocked or challenged for automated clients (Cloudflare 403, AWS 403, Vercel checkpoint); your files only. |
| `dfsa`, `sama` | Their robots.txt bars all crawlers except search engines; your files only. |
| `ksa-boe` | laws.boe.gov.sa did not answer from the development network; your files only. |

## Writing a new adapter

An adapter is any object with a `name` and a `provisions()` method that
yields `Provision` objects with text loaded (`regllm/sources/base.py`). Take
an `HttpClient` (`regllm/sources/http.py`) instead of opening connections
yourself, so tests can pass a fake `fetch` and run offline; the test suite
blocks sockets. Register it in `regllm/sources/registry.py` to make it
available to `--source`.

## Adding a source from your own package

A source can also live in a separate package, for example for an internal
document store. Describe it with a `SourceSpec`:

```python
# my_package/source.py
from regllm.errors import SourceError
from regllm.sources import LocalTextAdapter, SourceSpec


def make_adapter(options, client, clock):
    if not options.path:
        raise SourceError("--source mybank needs --path")
    return LocalTextAdapter(options.path)


SOURCE = SourceSpec(
    name="mybank",
    summary="MyBank rulebook, local files",
    network=False,
    position="user-files",
    factory=make_adapter,
)
```

Then register it under the `regllm.sources` entry-point group in that
package's `pyproject.toml`:

```toml
[project.entry-points."regllm.sources"]
mybank = "my_package.source:SOURCE"
```

Once the package is installed next to regllm, `regllm build --source mybank
--path rulebook/ -o out/` uses it, and `regllm build --help` lists it with its
package name.

- `factory` gets the same `SourceOptions` as the built-in sources, so a plug-in
  uses the existing flags and cannot add its own.
- Set `network=True` if the source fetches anything, and make every request
  through the `client` argument. `--offline` depends on both.
- `position` must be one of the three redistribution positions above. Set
  `position` on each `Provision` too: that is the value copied to the records.
- Built-in names always win. If two plug-ins use one name, the first package in
  alphabetical order wins. Either way regllm prints a warning naming both
  packages.
- A plug-in that fails to load is skipped with a warning. It is an error only
  when you select that source.

Plug-ins are Python code that runs when you use `--source`, so install only
packages you trust.

A plug-in source is responsible for its own text: its `position` must match
the rights you actually hold, and regllm's rule that it never fetches text
from sources marked user-supplied in [legal-positions.md](legal-positions.md)
applies to plug-ins too.
