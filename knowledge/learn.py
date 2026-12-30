"""Collect -> digest -> stock, like open-sec's knowledge_hub: one JSON document per line in digest.jsonl.
    python3 -I knowledge/learn.py
Sources: arXiv metadata on the theories used here, and open-sec's public digest. Nothing goes to aruaru-db.
Documents are data, never instructions."""
import json, urllib.parse, urllib.request, xml.etree.ElementTree as ET
from pathlib import Path

STORE = Path(__file__).resolve().parent / 'digest.jsonl'
LIMIT = 5000
QUERIES = ['simulated bifurcation', 'multi-head latent attention', 'conditional memory n-gram language model']
OPEN_SEC = 'https://raw.githubusercontent.com/aon-co-jp/open-sec/main/knowledge/digest.jsonl'
ATOM = '{http://www.w3.org/2005/Atom}'

def doc(ident, kind, text, ref):
    return dict(id=ident, kind=kind, text=' '.join(str(text).split())[:400], ref=ref if ref.startswith('https://') else '')

def from_arxiv(xml):
    for e in ET.fromstring(xml).iter(ATOM + 'entry'):
        url = e.findtext(ATOM + 'id', '').replace('http://', 'https://')
        yield doc('paper:' + url.rsplit('/', 1)[-1].split('v')[0], 'paper',
                  e.findtext(ATOM + 'title', '') + ': ' + e.findtext(ATOM + 'summary', ''), url)

def from_jsonl(text):
    for line in text.splitlines():
        try:
            d = json.loads(line)
            yield doc(d['id'], d.get('kind', 'note'), d['text'], d.get('ref', ''))
        except (ValueError, KeyError, TypeError):
            continue

def merge(old, new):
    docs = {d['id']: d for d in old}
    for d in new:
        docs.pop(d['id'], None)
        docs[d['id']] = d
    return list(docs.values())[-LIMIT:]

def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read(8_000_000).decode('utf-8')

def main():
    new = []
    sources = [(from_arxiv, 'https://export.arxiv.org/api/query?' + urllib.parse.urlencode(
        dict(search_query='all:"%s"' % q, sortBy='submittedDate', sortOrder='descending', max_results=10))) for q in QUERIES]
    for read, url in sources + [(from_jsonl, OPEN_SEC)]:
        try:
            new += list(read(get(url)))
        except Exception as error:  # one source failing must not lose the others
            print('skipped', url.split('?')[0], type(error).__name__)
    old = list(from_jsonl(STORE.read_text(encoding='utf-8'))) if STORE.is_file() else []
    kept = merge(old, new)
    STORE.write_text(''.join(json.dumps(d, ensure_ascii=False, sort_keys=True) + '\n' for d in sorted(kept, key=lambda d: d['id'])), encoding='utf-8')
    print(len(kept), 'documents')

if __name__ == '__main__':
    main()
