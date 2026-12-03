#!/usr/bin/env python3
# Lamplight 0272 test (LLAMA_DOCUMENTS=1): documents in chat requests, read with FLYX's readers. Adapted from FLYX's
# tests/apps/flyx-server/documents.py (enwove/flyx, Apache-2.0, Copyright 2026 The flyx Authors): the same made-up
# PDF / Word / PowerPoint / Excel files and the same expected <document> text.
# On the real llama-server with a tiny made-up brain (test-llama-archs -a '^llama$' -o DIR makes one) and the chatml
# template:
#   - OpenAI chat's file part (POST /apply-template): the prompt holds the very <document> text FLYX gives;
#   - Anthropic's document block (POST /v1/messages/count_tokens): the same count as the text written out by hand,
#     in a user message and in a tool result;
#   - pages selects a PDF's pages; a URL is never fetched (400); a damaged file is 400 naming the document;
#   - without the key, a file part is refused as before.
#   python3 lamplight/tests/documents.py <folder with llama-server> <tiny brain .gguf> [work folder]
import atexit, base64, io, json, os, subprocess, sys, tempfile, time, urllib.request, urllib.error, zipfile, zlib
if len(sys.argv) < 3:
    sys.exit('usage: documents.py <folder with llama-server> <tiny brain .gguf> [work folder]')
BIN = os.path.join(os.path.abspath(sys.argv[1]), 'llama-server.exe' if os.name == 'nt' else 'llama-server')
MODEL = os.path.abspath(sys.argv[2])
WORK = os.path.abspath(sys.argv[3]) if len(sys.argv) > 3 else tempfile.mkdtemp(prefix='docs-')
os.makedirs(WORK, exist_ok=True)

fails = 0
def check(name, ok, why=''):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name + (f' ({str(why)[:600]})' if why and not ok else ''), flush=True)
    fails += not ok

PORT = 50372
procs = []
atexit.register(lambda: [q.kill() for q in procs])
def start(env, log):
    path = os.path.join(WORK, f'{log}.log')
    p = subprocess.Popen([BIN, '-m', MODEL, '--port', str(PORT), '-c', '4096', '-np', '1', '-t', '2', '--chat-template', 'chatml'],
                         stdout=subprocess.DEVNULL, stderr=open(path, 'w'), env={**os.environ, **env})
    procs.append(p)
    for _ in range(300):
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=1).read(); return p
        except Exception: time.sleep(0.2)
    raise SystemExit('server did not start: ' + open(path).read()[-2000:])
def post(path, body):
    r = urllib.request.Request(f'http://127.0.0.1:{PORT}{path}', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    try:
        return 200, json.loads(urllib.request.urlopen(r, timeout=120).read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b'{}')

# ---- the files (from FLYX's test)
def pdf(pages, compress=True):
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for lines in pages:
        ops = "BT /F1 12 Tf 14 TL 72 720 Td " + " T* ".join("(%s) Tj" % line for line in lines) + " ET"
        data = zlib.compress(ops.encode("latin-1")) if compress else ops.encode("latin-1")
        objects.append((b"<< /Length %d %s>>\nstream\n" % (len(data), b"/Filter /FlateDecode " if compress else b"")) + data + b"\nendstream")
        objects.append("<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>" % len(objects))
        kids.append("%d 0 R" % len(objects))
    objects[1] = "<< /Type /Pages /Kids [%s] /Count %d >>" % (" ".join(kids), len(kids))
    out = bytearray(b"%PDF-1.7\n")
    offsets = []
    for i, body in enumerate(objects):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % (i + 1) + (body if isinstance(body, bytes) else body.encode()) + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return bytes(out)
def office(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in files.items():
            z.writestr(name, text)
    return buf.getvalue()
W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
DOCX = office({"word/document.xml": f'<w:document {W}><w:body><w:p><w:r><w:t>Hello from Word.</w:t></w:r></w:p>'
                                    '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>a</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r>'
                                    '<w:t>b</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>'})
R = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
PPTX = office({
    "ppt/presentation.xml": f'<p:presentation {R} xmlns:p="p"><p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst></p:presentation>',
    "ppt/_rels/presentation.xml.rels": '<Relationships><Relationship Id="rId1" Target="slides/slide1.xml"/></Relationships>',
    "ppt/slides/slide1.xml": '<p:sld xmlns:a="a" xmlns:p="p"><a:p><a:r><a:t>One slide</a:t></a:r></a:p></p:sld>'})
XLSX = office({
    "xl/workbook.xml": f'<workbook {R}><sheets><sheet name="S" r:id="rId1"/></sheets></workbook>',
    "xl/_rels/workbook.xml.rels": '<Relationships><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
    "xl/worksheets/sheet1.xml": '<worksheet><sheetData><row><c r="A1" t="inlineStr"><is><t>x</t></is></c>'
                                '<c r="B1"><v>2</v></c></row></sheetData></worksheet>'})
DOCX_MEDIA = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
b64 = lambda d: base64.b64encode(d).decode()
REPORT = pdf([["Alpha line.", "Second line."], ["Beta page."], ["Gamma page."]])

# ---- with the key
start({'LLAMA_DOCUMENTS': '1'}, 'on')

def oai_prompt(parts):
    status, r = post('/apply-template', {'messages': [{'role': 'user', 'content': parts}]})
    return status, r.get('prompt', r)
def file_part(data, name, media=None, **extra):
    f = {'filename': name, 'file_data': f'data:{media or "application/octet-stream"};base64,{b64(data)}', **extra}
    return {'type': 'file', 'file': f}

cases = [
    ('a PDF, pages 1-2', file_part(REPORT, 'r.pdf', 'application/pdf', pages='1-2'),
     '<document name="r.pdf" pages="3" selected="1-2">\n[page 1]\nAlpha line.\nSecond line.\n\n[page 2]\nBeta page.\n</document>\n'),
    ('a .docx', file_part(DOCX, 'w.docx', DOCX_MEDIA), '<document name="w.docx">\nHello from Word.\na | b\n</document>\n'),
    ('a .pptx named by its file', file_part(PPTX, 'p.pptx'), '<document name="p.pptx" slides="1">\n[slide 1]\nOne slide\n</document>\n'),
    ('an .xlsx', file_part(XLSX, 'x.xlsx'), '<document name="x.xlsx" sheets="1">\n[sheet S]\nx | 2\n</document>\n'),
]
for what, part, want in cases:
    status, got = oai_prompt([part, {'type': 'text', 'text': 'Summarize.'}])
    # llama.cpp's chat templates join a message's text parts with a line break, so a blank line follows </document>
    check(f'0272 OpenAI chat file part: {what}', status == 200 and want + '\nSummarize.' in got, (status, got))

def count(messages):
    status, r = post('/v1/messages/count_tokens', {'model': 'm', 'messages': messages})
    return status, r.get('input_tokens', r)
def same_as(content, text, what):
    s1, got = count([{'role': 'user', 'content': content}])
    s2, want = count([{'role': 'user', 'content': [{'type': 'text', 'text': text}]}])
    check(f'0272 Anthropic document: {what}', s1 == s2 == 200 and got == want, (s1, got, s2, want))
def document(data, media, title=None, **extra):
    block = {'type': 'document', 'source': {'type': 'base64', 'media_type': media, 'data': b64(data)}, **extra}
    if title:
        block['title'] = title
    return block
one = count([{'role': 'user', 'content': [document(REPORT, 'application/pdf', 'r.pdf', pages='1')]}])[1]
two = count([{'role': 'user', 'content': [document(REPORT, 'application/pdf', 'r.pdf', pages='1-2')]}])[1]
check('0272 pages: more pages, more tokens', isinstance(one, int) and isinstance(two, int) and two > one > 20, (one, two))
same_as([document(REPORT, 'application/pdf', 'r.pdf', pages='1-2'), {'type': 'text', 'text': 'Summarize.'}],
        '<document name="r.pdf" pages="3" selected="1-2">\n[page 1]\nAlpha line.\nSecond line.\n\n[page 2]\nBeta page.\n</document>\nSummarize.',
        "a PDF's pages 1-2")
same_as([document(DOCX, DOCX_MEDIA, 'w.docx')], '<document name="w.docx">\nHello from Word.\na | b\n</document>\n', 'a .docx')
same_as([{'type': 'document', 'source': {'type': 'text', 'media_type': 'text/plain', 'data': 'plain\r\nnotes'},
          'title': 'n.txt', 'context': 'from the wiki'}],
        '<document name="n.txt">\n<context>from the wiki</context>\nplain\nnotes\n</document>\n', 'a text document with context')
def tool_turn(content):
    return [{'role': 'user', 'content': 'Read it.'},
            {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 't1', 'name': 'Read', 'input': {}}]},
            {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 't1', 'content': content}]}]
s1, got = count(tool_turn([document(pdf([['Tool page.']]), 'application/pdf')]))
s2, want = count(tool_turn([{'type': 'text', 'text': '<document pages="1">\n[page 1]\nTool page.\n</document>\n'}]))
check("0272 a tool result's document (Claude Code reading a PDF)", s1 == s2 == 200 and got == want, (s1, got, s2, want))

status, r = oai_prompt([{'type': 'file', 'file': {'filename': 'u.pdf', 'file_data': 'https://example.com/u.pdf'}}])
check('0272 a URL is never fetched (400)', status == 400, (status, r))
status, r = oai_prompt([file_part(b'%PDF-1.7\nnot really', 'bad.pdf', 'application/pdf')])
check('0272 a damaged PDF: 400 naming the document', status == 400 and 'bad.pdf' in json.dumps(r), (status, r))
status, r = oai_prompt([file_part(REPORT, 'r.pdf', 'application/pdf', pages='9')])
check('0272 a page past the end: 400', status == 400, (status, r))
for p in procs: p.kill()

# ---- without the key
start({}, 'off')
status, r = oai_prompt([file_part(DOCX, 'w.docx', DOCX_MEDIA)])
check('0272 off: a file part is refused as before', status == 400 or status == 500, (status, r))
for p in procs: p.kill()

print('ALL PASS' if fails == 0 else f'{fails} FAILED')
sys.exit(1 if fails else 0)
