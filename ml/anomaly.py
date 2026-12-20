"""팟캐스트 에피소드 이상 탐지: 사람이 정한 규칙과 데이터에서 배운 모델 비교.

규칙 검사(podcast_quality_check.py)는 "채널 보통 길이의 5%보다 짧으면 이상"처럼 기준값을 사람이 정했다.
여기서는 기준값 없이, 에피소드마다 "그 채널의 평소 모습에서 얼마나 벗어났나"를 여러 특징으로 재고
IsolationForest가 드문 조합을 높은 점수로 올리게 한다. 정답 칸을 주지 않는 비지도 학습이다.

평가 기준
- 실제 오류 26건(규칙이 잡고 음성 길이를 재서 확인한 것)이 점수 순위 몇 위 안에 드는가
- 일부러 심은 오류가 몇 위에 오는가
- 규칙이 안 잡은 상위 에피소드는 무엇인가(사람이 읽고 분류)
비교 기준선: 특징마다 채널 안 표준 점수(중앙값과 MAD)를 구해 가장 큰 값으로 줄 세우기.
"""
import csv, math, statistics, sys
from collections import defaultdict
from datetime import timezone, timedelta
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest

HERE = Path(__file__).resolve().parent
for d in (HERE.parent, HERE.parent / 'deliver'):  # 저장소에서는 상위 폴더, 작업공간에서는 deliver
    if (d / 'podcast_quality_check.py').exists(): sys.path.insert(0, str(d)); break
import podcast_quality_check as pq  # noqa: E402

KST = timezone(timedelta(hours=9))
FEATS = ['길이', '설명 길이', '목차 초과', '앞 회차와 간격', '제목 길이', '공개 시각']


def features(db):
    """에피소드마다 특징 6개. 모두 '그 채널의 평소 값'과 비교한 값이라 채널끼리 섞어도 된다."""
    E = [e for e in db['public.episodes'] if e['duration_ms'] and e['release_at']]
    by = defaultdict(list)
    for e in E:
        e['_d'] = int(e['duration_ms']) / 1000
        e['_t'] = pq.ts(e['release_at'])
        by[e['show_trackid']].append(e)
    rows, keep = [], []
    for k, v in by.items():
        v.sort(key=lambda e: e['_t'])
        md = statistics.median(e['_d'] for e in v)
        mdesc = statistics.median(len(e['description'] or '') for e in v)
        mtitle = statistics.median(len(e['title'] or '') for e in v)
        gaps = [(b['_t'] - a['_t']).total_seconds() / 86400 for a, b in zip(v, v[1:])]
        mgap = statistics.median(gaps) if gaps else 7.0
        hours = [e['_t'].astimezone(KST).hour + e['_t'].minute / 60 for e in v]
        mh = math.degrees(math.atan2(sum(math.sin(math.radians(h * 15)) for h in hours),
                                     sum(math.cos(math.radians(h * 15)) for h in hours))) / 15 % 24
        for i, e in enumerate(v):
            c = pq.chapters(e['description'] or '')
            gap = gaps[i - 1] if i else mgap
            h = hours[i]
            dh = min(abs(h - mh), 24 - abs(h - mh))
            rows.append([
                math.log(max(e['_d'], 1) / max(md, 1)),
                math.log((len(e['description'] or '') + 1) / (mdesc + 1)),
                max(0.0, c[-1] / e['_d'] - 1) if c else 0.0,
                math.log((max(gap, 0) + 0.05) / (mgap + 0.05)),
                math.log((len(e['title'] or '') + 1) / (mtitle + 1)),
                dh / 12,
            ])
            keep.append(e)
    return np.array(rows), keep


def robust_z(X):
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0) * 1.4826
    mad[mad == 0] = np.std(X, axis=0)[mad == 0] + 1e-9
    return np.abs(X - med) / mad


def scores(X, seed=0):
    m = IsolationForest(n_estimators=500, random_state=seed).fit(X)
    return -m.score_samples(X)  # 클수록 이상


def ranks(s):
    order = np.argsort(-s, kind='stable')
    r = np.empty(len(s), int)
    r[order] = np.arange(1, len(s) + 1)
    return r


def load_labels(repo):
    """실제 오류: 규칙이 '잘못'으로 판정한 짧은 방송 3개 + 음성 길이를 재서 기록이 틀린 것으로 나온 것."""
    bad = {}
    for r in csv.DictReader(open(repo / 'quality_results.csv', encoding='utf-8-sig')):
        if r['판정'] == '잘못' and r['에피소드 번호']:
            bad[r['에피소드 번호']] = r['검사']
    for r in csv.DictReader(open(repo / 'length_check.csv', encoding='utf-8-sig')):
        # 칼 뉴포트 쇼는 광고를 끼워 넣는 서버라 들을 때마다 길이가 달라 보고서에서 오류로 세지 않았다
        if r['채널'].startswith('The Cal Newport') : continue
        if '틀림' in r['결과'] or '다름' in r['결과']:
            bad[r['에피소드 번호']] = '목차와 길이 불일치: ' + r['결과']
    flagged = {r['에피소드 번호'] for r in csv.DictReader(open(repo / 'quality_results.csv', encoding='utf-8-sig')) if r['에피소드 번호']}
    return bad, flagged


def main():
    dump, repo = Path(sys.argv[1]), Path(sys.argv[2])
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path('.')
    db = pq.read_dump(dump, {'public.episodes', 'public.shows', 'public.show_snapshots', 'public.runs'})
    name = {s['trackid']: s['title'] for s in db['public.shows']}
    X, E = features(db)
    ids = [e['episode_id'] for e in E]
    print(f'특징을 만든 에피소드 {len(E):,}개 (길이나 공개 시각이 빈 것은 제외), 특징 {len(FEATS)}개')

    s_if = scores(X)
    s_base = robust_z(X).max(axis=1)
    r_if, r_base = ranks(s_if), ranks(s_base)

    bad, flagged = load_labels(repo)
    have = [i for i, x in enumerate(ids) if x in bad]
    print(f'\n[1] 실제 오류 {len(bad)}건 중 특징이 있는 {len(have)}건이 순위 몇 위 안에 드나 (전체 {len(E):,}개)')
    for K in (50, 100, 200, 310, 500):
        a = sum(r_if[i] <= K for i in have)
        b = sum(r_base[i] <= K for i in have)
        print(f'  상위 {K:>4}개: IsolationForest {a:>2}건, 기준선 {b:>2}건')
    print('  가장 낮게 놓인 실제 오류(IsolationForest 순위):',
          sorted(int(r_if[i]) for i in have)[-5:])

    # 같은 모델을 씨앗만 바꿔 5번: 순위가 흔들리는지
    rec = []
    for seed in range(5):
        r = ranks(scores(X, seed))
        rec.append(sum(r[i] <= 200 for i in have))
    print(f'  씨앗 5개에서 상위 200개 안에 든 수: {rec}')

    # 특징을 하나씩 빼 보기
    print('\n[2] 특징을 하나씩 뺐을 때 상위 200개 안에 드는 실제 오류 수')
    for j, f in enumerate(FEATS):
        r = ranks(scores(np.delete(X, j, axis=1)))
        print(f'  {f} 뺌: {sum(r[i] <= 200 for i in have)}건')

    # 심은 오류
    print('\n[3] 일부러 심은 오류의 순위 (심은 사본으로 다시 학습)')
    bad_db, _ = pq.plant(db)
    X2, E2 = features(bad_db)
    r2 = ranks(scores(X2))
    rb2 = ranks(robust_z(X2).max(axis=1))
    planted = [(i, e) for i, e in enumerate(E2)
               if e['title'] in ('심은 짧은 방송', 'Season 9 Trailer (심음)') or e['duration_ms'] == '90000000'
               or (e['release_at'] or '').startswith('2031') or (e['description'] or '').endswith('9:59:00 끝')]
    for i, e in planted:
        print(f'  {r2[i]:>5}위 (기준선 {rb2[i]:>5}위)  {e["title"][:40]}  길이 {e["_d"]:.0f}초  공개 {e["release_at"][:10]}')
    print('  특징으로 표현되지 않는 오류(빈 칸, 같은 번호, 같은 주소, 수집 빠진 날)는 이 모델이 볼 수 없다')

    # 규칙이 안 잡은 상위
    print('\n[4] 규칙이 하나도 잡지 않은 에피소드 중 IsolationForest 상위 30개')
    Z = robust_z(X)
    rows = []
    order = np.argsort(-s_if)
    n = 0
    for i in order:
        if ids[i] in flagged: continue
        e = E[i]
        top = sorted(range(len(FEATS)), key=lambda j: -Z[i, j])[:2]
        why = ', '.join(f'{FEATS[j]}({X[i, j]:+.2f})' for j in top)
        rows.append([int(r_if[i]), name.get(e['show_trackid'], ''), e['episode_id'], e['title'], round(e['_d'] / 60, 1),
                     e['release_at'][:16], len(e['description'] or ''), why])
        n += 1
        if n == 30: break
    for r in rows:
        print(f'  {r[0]:>4}위 | {r[1][:28]:<28} | {r[3][:40]:<40} | {r[4]}분 | {r[5]} | 설명 {r[6]}자 | {r[7]}')

    # 모델이 올린 것 중 공개 시각 특징으로 걸린 묶음: 시각 없이 날짜만 있는 값인지
    E_all = [e for e in db['public.episodes'] if e['release_at']]
    mid = [e for e in E_all if pq.ts(e['release_at']).strftime('%H:%M:%S') == '00:00:00']
    cnt = defaultdict(int)
    for e in mid: cnt[name.get(e['show_trackid'], '')] += 1
    print(f'\n[5] 공개 시각이 UTC 0시 0분 0초 정각인 에피소드 {len(mid)}개 / {len(E_all):,}개, 채널 {len(cnt)}곳')
    for k, v in sorted(cnt.items(), key=lambda x: -x[1])[:5]: print(f'  {k[:40]}: {v}개')

    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'ml_scores.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['순위', '이상 점수', '기준선 순위', '채널', '에피소드 번호', '제목', '규칙이 잡음', '실제 오류'] + FEATS)
        for i in order:
            e = E[i]
            w.writerow([int(r_if[i]), round(float(s_if[i]), 4), int(r_base[i]), name.get(e['show_trackid'], ''), e['episode_id'], e['title'],
                        '예' if ids[i] in flagged else '', bad.get(ids[i], '')] + [round(float(x), 3) for x in X[i]])
    with open(out / 'ml_new_top30.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['순위', '채널', '에피소드 번호', '제목', '길이(분)', '공개', '설명 글자 수', '많이 벗어난 특징'])
        w.writerows(rows)


if __name__ == '__main__':
    main()
