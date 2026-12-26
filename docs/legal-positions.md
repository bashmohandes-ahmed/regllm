# Legal position by jurisdiction

regllm reads regulation from public sources and turns it into training and
evaluation data. Whether that data may contain the regulation's own words
depends on each source's copyright rules and terms of use. This page sets out
the position regllm takes for every source it supports, and how the tool
behaves as a result.

**This is our reading of the published terms, checked in December 2026. It is
not legal advice.** Terms change. If your firm will redistribute a dataset,
have your own counsel confirm the position for the sources you use.

## The three positions

| Position | What it means | What regllm does |
|---|---|---|
| **Ships text** | The law or the source's terms allow reuse, usually with attribution. | Fetches the text, keeps short verbatim quotes in records, and writes the attribution into every provision. |
| **Fetch for the user** | You may read and use the text, but the terms don't allow us to redistribute it. | Fetches on your request for your own use. Datasets built from it are for use inside your firm; regllm warns you before you share them. |
| **Your files only** | The terms ban automated access, or the site blocks honest automated clients. | Never connects to the site. Reads copies you have obtained yourself and marks every record so it isn't redistributed by mistake. |

regllm never disguises itself as a web browser, never works around a bot
challenge, and follows each source's published rate limits and access windows.

## Summary

| Jurisdiction | Source | Position | Basis |
|---|---|---|---|
| United States | eCFR (incl. SEC rules in 17 CFR) | Ships text | US Government works are not subject to copyright (17 U.S.C. §105). |
| United States | sec.gov | Ships text | SEC states site information may be copied without permission. Fetching requires your own contact User-Agent and at most 10 requests a second. |
| European Union | EUR-Lex (CELLAR) | Ships text | Commission Decision 2011/833/EU; consolidated texts under CC BY 4.0. Only the Official Journal is authentic. |
| United Kingdom | legislation.gov.uk | Ships text | Open Government Licence v3.0. |
| United Kingdom | FCA Handbook | Your files only | The FCA cites the Open Government Licence, but the Handbook site's own terms ban bots and republication, and there is no public API. Unresolved until the FCA confirms in writing. |
| Singapore | Singapore Statutes Online | Ships text, with conditions | The Attorney-General's Chambers permits reuse of legislation with acknowledgement; automated extraction only 03:00 to 07:00 Singapore time. |
| Singapore | MAS notices and guidelines | Your files only | MAS terms forbid reproduction or redistribution without written permission. |
| India | India Code | Fetch for the user | The portal's policy prohibits copying and systematic extraction without permission. Gazetted rules and regulations may be reproduced (Copyright Act 1957, s.52(1)(q)(i)). |
| India | SEBI | Your files only | Reproduction requires permission by email. |
| India | RBI | Your files only | RBI allows exact, unmodified quotes with credit, but its site blocks honest automated clients, so regllm reads your copies. Quotes must stay unmodified. |
| India | IFSCA | Your files only | All rights reserved; no reuse policy published. |
| Brazil | Planalto, CVM, Banco Central do Brasil | Ships text | Laws, decrees, regulations and other official acts are not protected (Lei 9.610/1998, art. 8, IV). |
| Japan | e-Gov law search | Ships text | Laws and regulations are not protected (Copyright Act art. 13); portal content under the Public Data License 1.0, compatible with CC BY 4.0. |
| Japan | FSA | Ships text | Notices and guidelines are not protected (art. 13); site terms based on the Public Data License 1.0. |
| Japan | Japanese Law Translation | Your files only, labelled unofficial | Public Data License 1.0, but the translations are not official texts and the site needs an interactive session. |
| Australia | Federal Register of Legislation (legislation.gov.au): Acts and legislative instruments, including ASIC instruments and APRA prudential standards registered there | Ships text | CC BY 4.0, except the Commonwealth Coat of Arms and where otherwise noted (terms of use, opened 23 December 2026). The attribution wording is prescribed and carries the download date. robots.txt asks for a 10 second crawl delay on www.legislation.gov.au and disallows `/assets/`; regllm reads the keyless API at api.prod.legislation.gov.au instead, at most one request a second. No published rate limit for the API was found (unverified). |
| United Arab Emirates | Federal laws (uaelegislation.gov.ae) | Your files only; the law's own text may ship | Official texts, including translations, are not protected (Federal Decree-Law No. 38 of 2021, Art. 3(2)). The portal blocks automated clients, so regllm reads your copies. You may mark quotes of the law itself as `ships`; leave out the portal's headings and notes. The Arabic text prevails. |
| United Arab Emirates | Central Bank of the UAE Rulebook | Your files only | The site refuses automated access, and its documents forbid reproduction without written permission. The Official Gazette text prevails. |
| United Arab Emirates | Capital Market Authority (formerly SCA) | Fetch for the user | Its terms prohibit unauthorised reproduction. The language a document was first issued in is the official one. |
| United Arab Emirates | VARA rulebooks | Fetch for the user | Copies allowed for personal, non-commercial use. |
| United Arab Emirates | DFSA Rulebook (DIFC) | Your files only | robots.txt bars all crawlers except search engines, and the terms forbid storing the text in any retrieval system without permission. Firms may share short extracts when advising, marked © Dubai Financial Services Authority. |
| United Arab Emirates | DIFC laws | Your files only | The site's terms forbid storing any of its content electronically, and it runs a bot check. |
| United Arab Emirates | ADGM and FSRA Rulebook | Your files only | The terms expressly ban text mining, scraping and automated querying. |
| Saudi Arabia | Bureau of Experts (laws.boe.gov.sa) | Your files only; the law's own text may ship | Laws, official documents and their official translations are not protected (Copyright Law, Royal Decree M/41, Art. 4). We could not reach the site reliably and found no terms of use, so regllm reads your copies. The Arabic text governs. |
| Saudi Arabia | SAMA Rulebook | Your files only | robots.txt bars all crawlers. The terms allow personal use only, and say the rulebook has no legal effect and some translations are under review. |
| Saudi Arabia | Capital Market Authority | Fetch for the user | The terms allow copies for personal use or use within your company, keeping © The Capital Market Authority. English texts are translations of the official Arabic. |

## The UAE and Saudi Arabia

Both countries' copyright laws exclude official legal texts, so the words of a
law can be used freely. The regulators' portals are a separate matter: almost
all of them restrict reuse in their terms, and most block automated access.
regllm therefore reads files you download yourself for nearly every Gulf
source, and never works around a block or a robots.txt rule. For federal UAE
laws and Saudi laws, quotes of the law itself may be shared; the portals'
headings, numbering and annotations should not be. In both countries the
Arabic text is authoritative and English versions are translations, so keep
the Arabic source alongside any English training data where you can.

Before any regllm dataset can include text from the DFSA, SAMA or Central
Bank of the UAE rulebooks, that regulator must give written permission. We
have not asked.

## CC BY 4.0 (Australia)

The Federal Register of Legislation licenses its content under Creative
Commons Attribution 4.0 International and prescribes the attribution: "Sourced
from the Federal Register of Legislation at [full date of download]..." for
unchanged content, "Based on content from..." for changed content. regllm
splits the text into sections and normalises whitespace, so the `au-frl` source
uses "Based on content from".

CC BY 4.0 is therefore a shipping licence: documents the `lexcore` source reads
with licence `CC-BY-4.0` also ship, with the attribution lexcore records for
them. lexcore's Australian section (Corporations Act s 911A) is one of them.

## Planned: South Korea, New Zealand and the Australian regulators' sites

These sources are on the roadmap and **not supported**: regllm has no
adapter for them yet, and nothing below changes how regllm behaves today. The
table records the position each adapter would take. Where it says
"unverified", we could not open the source's own page and the point must be
checked before the adapter is merged. South Korea is tracked in #165 and New
Zealand in #166. The APRA and ASIC websites are left for a follow-up to #164.

Some findings reuse lexcore's jurisdiction register
([register/kr.yml](https://github.com/esploro-group/lexcore/blob/main/register/kr.yml),
[register/au.yml](https://github.com/esploro-group/lexcore/blob/main/register/au.yml),
read 23 December 2026), which records what lexcore opened in December 2026.
lexcore's register has no New Zealand entry.

| Jurisdiction | Source | Planned position | Basis |
|---|---|---|---|
| South Korea | law.go.kr (Korea Law Information Center, Ministry of Government Legislation): laws, decrees and FSC regulations (행정규칙) | Ships text | Laws, decrees and similar official texts are not protected (Copyright Act Art. 7). MOLEG's copyright policy says the law information it provides may be used freely, including for commercial purposes, and that leaving out the source (법제처) is an offence under Copyright Act Arts. 137 and 138 (open.law.go.kr usage guide, opened 23 December 2026; lexcore kr.yml, opened). law.go.kr has no legal effect: the Official Gazette (관보) does, and the Korean text prevails over translations. The Open API needs a free account and checks the calling server's registered IP address and domain on every call (an unregistered call returned "사용자 정보 검증에 실패하였습니다" on 23 December 2026, as lexcore also found). Terms warn that too many calls in a short time can get access restricted; no numeric limit is published on open.law.go.kr (unverified). FSC regulations on law.go.kr fall under the same position (lexcore kr.yml). |
| South Korea | Financial Supervisory Service (fss.or.kr) material, such as detailed enforcement rules (시행세칙) and guidance | Your files only | The FSS is not a government ministry, so whether Art. 7 covers its documents is unverified, and we did not read its copyright policy. Until both are checked, regllm would read your copies only. |
| South Korea | KLRI English translations (elaw.klri.re.kr) | Your files only, labelled unofficial | MOLEG says translations have no official effect and are for reference only. KLRI's own terms were not read (unverified). |
| Australia | APRA (apra.gov.au) | Ships text | All material is CC BY 4.0, except the Coat of Arms, the APRA and APRA Connect logos and third-party material; APRA asks for "© Australian Prudential Regulation Authority <year>" (copyright page, opened 23 December 2026). Prudential standards are also legislative instruments on the Federal Register, which is the preferred copy. |
| Australia | ASIC (asic.gov.au): regulatory guides, information sheets, reports, consultation papers, legislative instruments and the other classes ASIC lists | Ships text, verbatim only | ASIC lets anyone reproduce these ten classes of document verbatim under CC BY 4.0, acknowledging "© Australian Securities & Investments Commission: Reproduced with permission." (copyright page, opened 23 December 2026). Quotes must stay word for word. |
| Australia | Other ASIC material | Your files only | Needs ASIC's permission (same page). |
| New Zealand | legislation.govt.nz (Parliamentary Counsel Office), through the PCO legislation API | Ships text | There is no copyright in New Zealand legislation (Copyright Act 1994, s 27), and legislation on the site may be reproduced free of charge without specific permission; other site content is Crown copyright under a Creative Commons Attribution licence (copyright page as shown in search results; version not confirmed). We could not open the site: it answers honest automated clients with an AWS WAF challenge (HTTP 202, 23 December 2026), so regllm would never fetch its web pages. The PCO API (api.legislation.govt.nz, `/v0/works`, `/v0/versions/...`) needs a free key requested by email; keys are personal and must not be shared, and use is subject to "reasonable rate limits" (developer page as shown in search results). Daily limits and the API terms of use were not opened (unverified). |
| New Zealand | Reserve Bank of New Zealand (rbnz.govt.nz) | Your files only | The site refused our automated requests (HTTP 403, 23 December 2026) and we could not read its copyright page. A second-hand summary says reproduction is allowed with acknowledgement, under the Bank's own terms rather than CC BY (unverified). |
| New Zealand | Financial Markets Authority (fma.govt.nz) | Your files only | Search results show the copyright page licensing site material under CC BY 4.0 (not opened: the site serves a Cloudflare challenge). Its robots.txt sets `Content-Signal: ai-train=no`, which says content may not be collected for training AI models. regllm would never fetch it, and a firm should check the FMA's position before training on copies it saves. |

What regllm would need to change first:

- **Your own keys.** Both the Korean and New Zealand APIs tie access to the
  person or server that registered. regllm would read your key from an
  environment variable and never ship a shared one.

Planned attribution strings (to be confirmed in each adapter's pull request):

- **law.go.kr:** 출처: 국가법령정보센터(법제처), https://www.law.go.kr, <조회일>. 관보에 게재된 내용이 효력을 가짐.
- **APRA:** © Australian Prudential Regulation Authority <year>. Licensed under CC BY 4.0.
- **ASIC:** © Australian Securities & Investments Commission: Reproduced with permission. Licensed under CC BY 4.0.
- **legislation.govt.nz:** Source: New Zealand Legislation (Parliamentary Counsel Office), https://www.legislation.govt.nz, retrieved <date>. No copyright in New Zealand legislation (Copyright Act 1994, s 27).

## Attribution strings

regllm writes these into each provision's `source_licence` field, and every
exporter carries them into the training files' metadata.

- **eCFR:** Source: Electronic Code of Federal Regulations (eCFR), ecfr.gov, current as of <date>. US Government work, public domain; not the official legal edition.
- **EUR-Lex:** © European Union, https://eur-lex.europa.eu. Re-used under Commission Decision 2011/833/EU; excerpted and reformatted by regllm. Only the Official Journal is authentic.
- **legislation.gov.uk:** Contains public sector information licensed under the Open Government Licence v3.0.
- **Singapore Statutes Online:** © Government of Singapore, reproduced with the permission of the Attorney-General's Chambers. Unofficial text from Singapore Statutes Online; check https://sso.agc.gov.sg for the latest version.
- **Brazil:** Fonte: <Planalto – Presidência da República | CVM | Banco Central do Brasil>, <URL>. Texto não substitui o publicado no DOU.
- **e-Gov (Japan):** 出典：e-Gov法令検索（デジタル庁）、公共データ利用規約（第1.0版）、regllmが加工
- **FSA (Japan):** 出典：金融庁ウェブサイト（URL）を加工して作成
- **Federal Register of Legislation (Australia):** Based on content from the Federal Register of Legislation at <full date of download>. For the latest information on Australian Government law please go to https://www.legislation.gov.au. Licensed under CC BY 4.0.
- **RBI (your files):** Source: Reserve Bank of India, <URL>. Reproduced without modification.
- **UAE federal laws:** Federal Decree-Law No. <n> of <year>, unofficial English translation via uaelegislation.gov.ae; the Arabic text prevails.
- **UAE Capital Market Authority:** Source: UAE Capital Market Authority (uaecma.gov.ae). The official version is the signed original.
- **VARA:** Source: Dubai Virtual Assets Regulatory Authority (VARA) Rulebooks.
- **DFSA:** © Dubai Financial Services Authority.
- **Saudi laws:** Bureau of Experts at the Council of Ministers, unofficial translation; the governing text is the Arabic text.
- **SAMA:** Source: Saudi Central Bank (SAMA), www.sama.gov.sa, with a link to the page.
- **Saudi Capital Market Authority:** © The Capital Market Authority.

## What this means for your firm

- Data built only from **Ships text** sources can be shared, published or
  handed to a vendor for training, with the attribution kept.
- Data built from **Fetch for the user** or **Your files only** sources is for
  training inside your firm. regllm records the position on every provision,
  so `regllm stats` shows you which records can leave the building.
- Model weights trained on any of these sources are a separate question from
  redistributing the text. Ask your counsel.
