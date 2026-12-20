"""팟캐스트 데이터 품질 검사: 누락, 이상값, 중복, 시간 불일치

쓰는 법
  python podcast_quality_check.py 덤프파일.dump          검사하고 건수를 보여 준다
  python podcast_quality_check.py 덤프파일.dump --test   사본에 잘못된 값을 심어 검사기가 찾는지 본다
  python podcast_quality_check.py 덤프파일.dump --measure  목차가 길이를 넘는 방송의 실제 음성 길이를 잰다(인터넷 필요)
결과 파일: 검사결과.csv (걸린 행 전부, 판정과 이유 포함), 길이확인.csv (--measure). 원본 덤프는 읽기만 한다
판정: 잘못 = 고쳐야 하는 값 / 확인 필요 = 자료만으로는 못 정함 / 표시만 = 이유가 설명되는 정상 값
파이썬 3.9 이상, 추가 설치 없음
"""
import copy, csv, json, re, statistics, sys, zlib
from collections import defaultdict
from datetime import datetime, timedelta, timezone

# ---- 사람이 정하는 기준. 바꾸면 건수가 달라진다 ----
짧음_비율 = 0.05       # 그 채널 보통 길이(중간값)의 5%보다 짧으면 이상값
김_배수 = 5            # 보통 길이의 5배보다 길면 이상값
목차_최소 = 3          # 설명에 시각이 3줄 이상 순서대로 있어야 목차로 본다
목차_여유초 = 60       # 목차 시각이 방송 길이를 60초 넘게 벗어나면 불일치
API_한도 = 200         # 애플이 채널마다 주는 최대 개수
# 제목에 이 낱말이 있는 짧은 방송은 예고편이나 공지로 본다
예고_낱말 = re.compile(r'trailer|preview|teaser|promo|introducing|presenting|coming soon|sneak pe[ae]k|available now|'
                   r'announcement|hiring|is back|wrap-?up|hiatus|update|message|nominated|^intro$', re.I)

KST = timezone(timedelta(hours=9))
ESC = {'b': '\b', 'f': '\f', 'n': '\n', 'r': '\r', 't': '\t', 'v': '\v', '\\': '\\'}


def read_dump(path, want):
    """pg_dump -Fc 파일에서 필요한 표만 꺼낸다."""
    f = open(path, 'rb')
    if f.read(5) != b'PGDMP':
        sys.exit('pg_dump -Fc 파일이 아닙니다')
    major, minor, _, isz, osz, _ = f.read(6)
    ver = (major, minor)

    def rint():
        neg = f.read(1)[0]
        v = int.from_bytes(f.read(isz), 'little')
        return -v if neg else v

    def rstr():
        n = rint()
        return None if n < 0 else f.read(n).decode('utf-8')

    comp = f.read(1)[0] if ver >= (1, 15) else (1 if rint() else 0)
    if comp not in (0, 1):
        sys.exit('gzip이 아닌 압축은 읽지 못합니다')
    for _ in range(7): rint()
    for _ in range(3): rstr()
    toc = {}
    for _ in range(rint()):
        i = rint(); rint(); rstr(); rstr()
        tag, desc = rstr(), rstr(); rint()
        rstr(); rstr(); cp = rstr(); ns = rstr(); rstr()
        if ver >= (1, 14): rstr()
        if ver >= (1, 16): rint()
        rstr(); rstr()
        while rstr() is not None: pass
        f.read(1 + osz)
        if desc == 'TABLE DATA': toc[i] = (f'{ns}.{tag}', cp)
    un = lambda v: None if v == '\\N' else re.sub(r'\\(.)', lambda m: ESC.get(m[1], m[1]), v)
    out = {}
    while f.read(1):
        i = rint(); buf = bytearray()
        while (n := rint()) > 0: buf += f.read(n)
        if i not in toc or toc[i][0] not in want: continue
        name, cp = toc[i]
        cols = cp[cp.index('(') + 1:cp.index(')')].split(', ')
        text = (zlib.decompress(bytes(buf)) if comp else bytes(buf)).decode('utf-8')
        rows = []
        for line in text.split('\n'):
            if line == '\\.': break
            if line: rows.append(dict(zip(cols, map(un, line.split('\t')))))
        out[name] = rows
    return out


def ts(s):
    # 파이썬 3.10까지는 소수점 아래가 6자리여야 읽는다
    s = re.sub(r'\.(\d+)', lambda m: '.' + m[1].ljust(6, '0'), s)
    return datetime.fromisoformat(s + ':00' if re.search(r'[+-]\d\d$', s) else s)


LINE = re.compile(r'^\s*[\(\[•\-–*]*\s*(?:(\d{1,2}):)?([0-5]?\d):([0-5]\d)\b(?!\s*(?:[ap]\.?m\b|ET\b|PT\b))', re.I)


def chapters(text):
    """줄 맨 앞에 적힌 시각만 모은다. 문장 속 기록(마라톤 2:26:18)은 목차가 아니다."""
    out = []
    for line in re.split(r'\n|<br\s*/?>|</p>|</li>', text):
        m = LINE.match(re.sub(r'<[^>]+>', '', line))
        if m: out.append(int(m[1] or 0) * 3600 + int(m[2]) * 60 + int(m[3]))
    ok = len(out) >= 목차_최소 and all(a <= b for a, b in zip(out, out[1:]))
    return out if ok else []


def check(db):
    E, S = db['public.episodes'], db['public.shows']
    N, R = db['public.show_snapshots'], db['public.runs']
    name = {s['trackid']: s['title'] for s in S}
    by = defaultdict(list)
    for e in E:
        e['_d'] = int(e['duration_ms']) / 1000 if e['duration_ms'] else None
        by[e['show_trackid']].append(e)
    mid = {k: statistics.median([x['_d'] for x in v if x['_d']] or [0]) for k, v in by.items()}
    hits = []
    stat = {}

    def rule(kind, title, verdict, rows):
        stat[(kind, title)] = (len(rows), verdict)
        for e, why in rows:
            if 'episode_id' in e: hits.append([kind, title, verdict, name.get(e['show_trackid'], ''), e['episode_id'], e['title'], why])
            else: hits.append([kind, title, verdict, e.get('title') or '', '', '', why])

    def lost(e, col, key):
        """표에서는 비었는데 함께 보관한 원본 응답에는 값이 있으면 수집 중에 빠진 것이다."""
        return not (e[col] or '').strip() and str(json.loads(e['raw']).get(key) or '').strip()

    def again(key):
        """같은 값이 다시 나온 행. 첫 번째 행은 빼고 센다."""
        seen, out = {}, []
        for e in sorted(E, key=lambda e: ts(e['release_at']) if e['release_at'] else datetime.max.replace(tzinfo=timezone.utc)):
            k = key(e)
            if k is None: continue
            if k in seen: out.append((e, f"먼저 나온 것 {seen[k]['episode_id']} ({(seen[k]['release_at'] or '')[:10]})"))
            else: seen[k] = e
        return out

    # 누락
    pairs = [('description', 'description'), ('duration_ms', 'trackTimeMillis'), ('release_at', 'releaseDate')]
    rule('누락', '설명이 비어 있음', '표시만', [(e, '원본 응답에도 없음') for e in E if not (e['description'] or '').strip() and not lost(e, *pairs[0])])
    rule('누락', '방송 길이가 비어 있음', '표시만', [(e, '원본 응답에도 없음') for e in E if e['_d'] is None and not lost(e, *pairs[1])])
    rule('누락', '공개 시각이 비어 있음', '잘못', [(e, '') for e in E if not e['release_at'] and not lost(e, *pairs[2])])
    rule('누락', '원본에는 있는데 표에서 빠짐', '잘못', [(e, f'{c} 칸') for e in E for c, k in pairs if lost(e, c, k)])
    now = {}
    for n in sorted(N, key=lambda n: (n['snap_date'], n['fetched_at'])):
        if n['src'] != 'first-seen' and n['episodes']: now[n['trackid']] = int(n['episodes'])
    cap, odd = [], []
    for s in S:
        said, have = now.get(s['trackid'], int(s['episodes'] or 0)), len(by[s['trackid']])
        if have < said: (cap if have >= API_한도 else odd).append((s, f'채널 표시 {said}개, 보관 {have}개'))
    rule('누락', f'일부만 보관: 애플 한도 {API_한도}개 때문', '표시만', cap)
    rule('누락', '일부만 보관: 한도로 설명 안 됨', '확인 필요', odd)
    days = defaultdict(set)
    for r in R: days[ts(r['ranat']).astimezone(KST).date()].add(r['term'])
    base = {r['term'] for r in R if r['source'] == 'make'}
    a, b, gone = min(days), max(days), []
    while a <= b:
        gone += [({'title': t}, f'{a} 수집 기록 없음') for t in sorted(base - days.get(a, set()))]
        a += timedelta(days=1)
    rule('누락', '수집이 빠진 날(검색어별)', '잘못', gone)
    # 이상값
    short = [(e, f"{e['_d']:.0f}초, 보통 {mid[e['show_trackid']]/60:.0f}분") for e in E if e['_d'] is not None and e['_d'] < 짧음_비율 * mid[e['show_trackid']]]
    rule('이상값', '너무 짧음: 예고편이나 공지', '표시만', [x for x in short if 예고_낱말.search(x[0]['title'])])
    rule('이상값', '너무 짧음: 예고편도 공지도 아님', '잘못', [x for x in short if not 예고_낱말.search(x[0]['title'])])
    rule('이상값', '그 채널 보통 길이의 5배보다 김', '확인 필요', [(e, f"{e['_d']/60:.0f}분, 보통 {mid[e['show_trackid']]/60:.0f}분") for e in E if e['_d'] is not None and e['_d'] > 김_배수 * mid[e['show_trackid']]])
    # 중복
    rule('중복', '에피소드 번호가 같음', '잘못', again(lambda e: e['episode_id']))
    rule('중복', '음성 파일 주소가 같음', '잘못', again(lambda e: e['audio_url']))
    same = again(lambda e: (e['show_trackid'], ' '.join(e['title'].lower().split())))
    byid = {e['episode_id']: e for e in E}
    near = [(e, w) for e, w in same if e['_d'] and (o := byid[w.split()[3]])['_d'] and abs(e['_d'] - o['_d']) <= 5]
    rule('중복', '재방송으로 보임: 제목이 같고 길이도 5초 안쪽', '표시만', near)
    rule('중복', '제목만 같음(길이는 다름)', '표시만', [x for x in same if x not in near])
    # 시간 불일치
    rule('시간 불일치', '수집한 때보다 공개 시각이 나중', '잘못', [(e, '') for e in E if e['release_at'] and ts(e['release_at']) > ts(e['first_seen_at'])])
    over = []
    for e in E:
        c = chapters(e['description'] or '') if e['_d'] else []
        if c and c[-1] > e['_d'] + 목차_여유초: over.append((e, f"길이 {e['_d']/60:.1f}분, 목차 마지막 {c[-1]/60:.1f}분"))
    rule('시간 불일치', '목차 시각이 방송 길이를 넘음', '확인 필요', over)
    g = defaultdict(list)
    for e in E:
        if e['release_at']: g[(e['show_trackid'], e['release_at'])].append(e)
    rule('시간 불일치', '한 채널에서 여러 개가 같은 시각에 공개', '표시만', [(e, f'{len(v)}개가 {k[1]}') for k, v in g.items() if len(v) > 1 for e in v])
    return stat, hits


def plant(db):
    """사본에 잘못된 값을 하나씩 심는다. 어느 검사의 건수가 몇 늘어야 하는지 함께 돌려준다."""
    d = copy.deepcopy(db); E = d['public.episodes']
    ok = [e for e in E if e['description'] and e['duration_ms'] and 1.2e6 < int(e['duration_ms']) < 6e6]
    use = iter(ok[::97]); want = defaultdict(int)
    e = next(use); e['description'] = None; want['원본에는 있는데 표에서 빠짐'] += 1
    e = next(use); e['duration_ms'] = None; want['원본에는 있는데 표에서 빠짐'] += 1
    e = next(use); e['release_at'] = None; want['원본에는 있는데 표에서 빠짐'] += 1
    for col, key, t in (('description', 'description', '설명이 비어 있음'), ('duration_ms', 'trackTimeMillis', '방송 길이가 비어 있음'), ('release_at', 'releaseDate', '공개 시각이 비어 있음')):
        e = next(use); j = json.loads(e['raw']); j.pop(key, None); e['raw'] = json.dumps(j); e[col] = None; want[t] += 1
    e = next(use); e['duration_ms'] = '3000'; e['title'] = '심은 짧은 방송'; e['description'] = 'x'; want['너무 짧음: 예고편도 공지도 아님'] += 1
    e = next(use); e['duration_ms'] = '3000'; e['title'] = 'Season 9 Trailer (심음)'; e['description'] = 'x'; want['너무 짧음: 예고편이나 공지'] += 1
    e = next(use); e['duration_ms'] = '90000000'; want['그 채널 보통 길이의 5배보다 김'] += 1
    e = next(use); e['release_at'] = '2031-01-01 00:00:00+00'; want['수집한 때보다 공개 시각이 나중'] += 1
    e = next(use); e['description'] = '00:00 시작\n05:00 본론\n9:59:00 끝'; want['목차 시각이 방송 길이를 넘음'] += 1
    e = next(use); n = dict(e, episode_id='1', audio_url='u1', release_at='2001-01-01 00:00:00+00', description='x'); E.append(n); want['재방송으로 보임: 제목이 같고 길이도 5초 안쪽'] += 1
    e = next(use); n = dict(e, title='심은 제목', episode_id='2', release_at='2001-01-02 00:00:00+00', description='x'); E.append(n); want['음성 파일 주소가 같음'] += 1
    day = sorted({r['ranat'][:10] for r in d['public.runs'] if r['source'] == 'make'})[5]
    d['public.runs'] = [r for r in d['public.runs'] if not (r['term'] == 'running' and r['ranat'][:10] == day)]
    want['수집이 빠진 날(검색어별)'] += 1
    return d, want


BITRATE = {(1, 1): [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
           (2, 1): [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160]}
RATE = {1: [44100, 48000, 32000], 2: [22050, 24000, 16000], 25: [11025, 12000, 8000]}


def frame(buf, i):
    """i 자리가 MP3(레이어3) 프레임 머리면 (비트레이트, 표본율, 프레임당 표본 수, 프레임 길이, MPEG판, 모노)를 돌려준다."""
    if i + 4 > len(buf) or buf[i] != 0xFF or buf[i + 1] & 0xE0 != 0xE0: return None
    h1, h2, h3 = buf[i + 1], buf[i + 2], buf[i + 3]
    ver = {3: 1, 2: 2, 0: 25}.get(h1 >> 3 & 3)
    bi, si = h2 >> 4, h2 >> 2 & 3
    if ver is None or (h1 >> 1 & 3) != 1 or bi in (0, 15) or si == 3: return None
    kbps, hz = BITRATE[(1 if ver == 1 else 2, 1)][bi], RATE[ver][si]
    spf = 1152 if ver == 1 else 576
    size = (144000 if ver == 1 else 72000) * kbps // hz + (h2 >> 1 & 1)
    return kbps, hz, spf, size, ver, h3 >> 6 == 3


def walk(buf, start=0, need=4):
    """앞뒤로 이어지는 프레임이 need개 이상인 첫 자리를 찾고, 거기서 끝까지 프레임을 따라간다."""
    for i in range(start, len(buf) - 4):
        f = frame(buf, i)
        if not f: continue
        j, got = i, []
        while (g := frame(buf, j)) and (not got or g[1] == got[0][1]):
            got.append(g); j += g[3]
        if len(got) >= need: return i, got
    return None, []


def mp3_seconds(url, fetch=None):
    """MP3 일부만 받아 길이를 잰다.
    1) 맨 앞 프레임에 전체 프레임 수(Xing, VBRI)가 적혀 있으면 그것으로 계산
    2) 없으면 파일 앞, 1/4, 1/2, 3/4 자리에서 이어진 프레임을 읽어 평균 비트레이트를 내고 파일 크기로 나눈다
       (첫 프레임 하나의 비트레이트만 쓰면 가변 비트레이트 파일에서 크게 틀린다)"""
    import urllib.request
    where = {'url': url}

    def get(a, b):
        if fetch: return fetch(url, a, b)
        q = urllib.request.Request(where['url'], headers={'Range': f'bytes={a}-{b}', 'User-Agent': 'Mozilla/5.0 podcast-quality-check'})
        with urllib.request.urlopen(q, timeout=30) as r:
            cr = r.headers.get('Content-Range') or ''
            if r.status != 206 or '/' not in cr: raise ValueError('부분 받기를 지원하지 않음')
            where['url'] = r.geturl()   # 광고 추적 주소를 거친 마지막 주소를 계속 쓴다. 같은 파일을 보게 하려는 것
            return r.read(b - a + 1), int(cr.split('/')[1])

    head, total = get(0, 9); off = 0
    if head[:3] == b'ID3':
        off = 10 + (head[6] << 21 | head[7] << 14 | head[8] << 7 | head[9]) + (10 if head[5] & 0x10 else 0)
    buf, _ = get(off, off + 65535)
    i, got = walk(buf)
    if not got: raise ValueError('MP3 프레임을 못 찾음')
    kbps, hz, spf, size, ver, mono = got[0]
    x = i + 4 + ((17 if mono else 32) if ver == 1 else (9 if mono else 17))
    if buf[x:x + 4] in (b'Xing', b'Info') and buf[x + 7] & 1:
        return int.from_bytes(buf[x + 8:x + 12], 'big') * spf / hz, '프레임 수 기록', f'{hz}Hz'
    if buf[i + 36:i + 40] == b'VBRI':
        return int.from_bytes(buf[i + 50:i + 54], 'big') * spf / hz, '프레임 수 기록', f'{hz}Hz'
    audio = total - off - i
    nbytes = nsec = 0; rates = set()
    for k, part in enumerate((0, 0.25, 0.5, 0.75)):
        if k == 0: b2, g2 = buf, got
        else:
            p = off + i + int(audio * part)
            b2, _ = get(p, p + 65535)
            _, g2 = walk(b2)
        for f in g2:
            if f[1] != hz: continue
            nbytes += f[3]; nsec += f[2] / hz; rates.add(f[0])
    if nsec < 5: raise ValueError('표본 프레임이 너무 적음')
    kind = '고정' if len(rates) == 1 else '가변'
    return audio / (nbytes / nsec), f'프레임 표본({kind} 비트레이트)', f"{hz}Hz {min(rates)}~{max(rates)}kbps"


def measure(db, hits):
    by = {e['episode_id']: e for e in db['public.episodes']}
    rows = [h for h in hits if h[1] == '목차 시각이 방송 길이를 넘음']
    print(f'\n[실제 길이 재기] {len(rows)}개')
    out, tally = [], defaultdict(int)
    for h in rows:
        e = by[h[4]]; apple = int(e['duration_ms']) / 1000; last = chapters(e['description'])[-1]
        try:
            sec, how, info = mp3_seconds(e['audio_url'])
            # 가변 비트레이트를 표본으로 잰 값은 오차가 있어 10%까지 같은 것으로 보고 결과에 (추정)을 붙인다
            guess = '가변' in how
            tol, tag = (max(목차_여유초, sec * 0.10), ' (추정)') if guess else (목차_여유초, '')
            if abs(sec - apple) <= tol: v = '목차가 틀림(길이 값은 실제와 같음)' + tag
            elif sec + tol >= last: v = '길이 값이 틀림(목차는 실제 길이 안)' + tag
            else: v = '둘 다 실제와 다름' + tag
            out.append([h[3], h[4], h[5], f'{apple/60:.1f}', f'{last/60:.1f}', f'{sec/60:.1f}', how, info, v])
        except Exception as x:
            v = '못 잼'; out.append([h[3], h[4], h[5], f'{apple/60:.1f}', f'{last/60:.1f}', '', '', '', f'못 잼: {x}'])
        tally[v] += 1
    with open('길이확인.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(['채널', '에피소드 번호', '제목', '기록된 길이(분)', '목차 마지막(분)', '실제 길이(분)', '잰 방법', '음성 정보', '결과']); w.writerows(out)
    for v, n in tally.items(): print(f'  {n:3}  {v}')
    print('  자세한 것은 길이확인.csv')


def main():
    if len(sys.argv) < 2: sys.exit(__doc__)
    for s in (sys.stdout, sys.stderr): s.reconfigure(encoding='utf-8')
    db = read_dump(sys.argv[1], {'public.episodes', 'public.shows', 'public.show_snapshots', 'public.runs'})
    stat, hits = check(copy.deepcopy(db))
    print(f"에피소드 {len(db['public.episodes']):,}개, 채널 {len(db['public.shows'])}개, 수집 기록 {len(db['public.runs'])}번")
    kind, total = None, defaultdict(int)
    for (k, t), (n, v) in stat.items():
        if k != kind: print(f'\n[{k}]'); kind = k
        print(f'  {n:5,}  {v:6s}  {t}'); total[v] += n
    print('\n판정별 합계: ' + ', '.join(f'{v} {total[v]}' for v in ('잘못', '확인 필요', '표시만')))
    with open('검사결과.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(['종류', '검사', '판정', '채널', '에피소드 번호', '제목', '이유']); w.writerows(hits)
    print(f'걸린 행 {len(hits):,}개를 검사결과.csv에 적었습니다')
    if '--measure' in sys.argv: measure(db, hits)
    if '--test' in sys.argv:
        bad, want = plant(db); after, _ = check(bad); miss = 0
        print('\n[시험] 잘못된 값을 심은 사본에서 건수가 늘었는지')
        for (k, t), (n, _) in stat.items():
            d = after[(k, t)][0] - n
            good = d == want[t]; miss += not good
            if want[t] or not good: print(f"  {'맞음' if good else '틀림'}  {t}: 심은 것 {want[t]}, 늘어난 것 {d}")
        print('  전부 찾음' if not miss else f'  {miss}개 검사가 예상과 다름')
        sys.exit(bool(miss))


if __name__ == '__main__':
    main()
