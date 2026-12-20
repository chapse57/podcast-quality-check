"""anomaly.py 결과를 확인, 원인, 영향, 조치 순서로 마무리한다.

1. 확인: 정답을 주고 학습시키는 방식(지도 학습)과 다른 비지도 모델(LOF)도 같은 기준으로 잰다
2. 원인: 모델이 찾은 새 패턴(0시 정각 공개, 짧은 회차)이 진짜 문제인지 데이터로 확인한다
3. 영향: 규칙만, 모델만, 둘 다 쓸 때 몇 건을 봐야 몇 건을 잡는지 센다
4. 조치: 확인된 것만 검사 규칙으로 옮긴다
"""
import statistics, sys
from collections import Counter, defaultdict
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neighbors import LocalOutlierFactor

from anomaly import FEATS, features, load_labels, pq, ranks, robust_z, scores

ET = ZoneInfo('America/New_York')


def supervised(X, y, groups, splitter, seed=0):
    """폴드마다 학습에 안 쓴 에피소드에 점수를 매기고, 모은 점수로 AP를 잰다."""
    s = np.zeros(len(y))
    for tr, te in splitter.split(X, y, groups):
        if y[tr].sum() == 0:
            s[te] = 0
            continue
        m = RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=seed, min_samples_leaf=2)
        m.fit(X[tr], y[tr])
        s[te] = m.predict_proba(X[te])[:, 1]
    return s


def within(r, idx, K):
    return int(sum(r[i] <= K for i in idx))


def main():
    dump, repo = Path(sys.argv[1]), Path(sys.argv[2])
    db = pq.read_dump(dump, {'public.episodes', 'public.shows'})
    name = {s['trackid']: s['title'] for s in db['public.shows']}
    X, E = features(db)
    ids = [e['episode_id'] for e in E]
    bad, flagged = load_labels(repo)
    y = np.array([1 if i in bad else 0 for i in ids])
    pos = np.where(y == 1)[0]
    groups = np.array([e['show_trackid'] for e in E])
    by_ch = Counter(name[groups[i]] for i in pos)
    print(f'정답 {y.sum()}건, 채널별: ' + ', '.join(f'{k[:24]} {v}' for k, v in by_ch.most_common()))

    print('\n[1-1] 지도 학습(랜덤 포레스트). 평가는 학습에 안 쓴 에피소드로만')
    base = y.mean()
    for title, sp in (('무작위로 5등분', StratifiedKFold(5, shuffle=True, random_state=0)),
                      ('채널 단위로 5등분 (시험 채널은 학습에 없음)', GroupKFold(5))):
        s = supervised(X, y, groups, sp)
        r = ranks(s)
        print(f'  {title}: 평균 정밀도(AP) {average_precision_score(y, s):.3f} (아무렇게나 줄 세우면 {base:.4f}), '
              f'상위 50개 안 {within(r, pos, 50)}건, 상위 200개 안 {within(r, pos, 200)}건')
        for ch in ("I'll Have Another", 'The Growth Guide'):
            idx = [i for i in pos if name[groups[i]].startswith(ch)]
            print(f'    {ch[:20]} {len(idx)}건 중 상위 200개 안: {within(r, idx, 200)}건')
    # 특징 중요도: 무엇을 보고 맞히는가
    m = RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=0, min_samples_leaf=2).fit(X, y)
    imp = sorted(zip(FEATS, m.feature_importances_), key=lambda x: -x[1])
    print('  전체로 학습했을 때 특징 중요도: ' + ', '.join(f'{f} {v:.2f}' for f, v in imp))

    print('\n[1-2] 다른 비지도 모델과 비교 (정답 없이 학습)')
    s_if = scores(X)
    s_lof = -LocalOutlierFactor(n_neighbors=35).fit(X).negative_outlier_factor_
    s_base = robust_z(X).max(axis=1)
    for t, s in (('IsolationForest', s_if), ('LOF(이웃과의 밀도 비교)', s_lof), ('통계 기준선', s_base)):
        r = ranks(s)
        print(f'  {t:<22} AP {average_precision_score(y, s):.4f}, 상위 200개 안 {within(r, pos, 200)}건, 상위 500개 안 {within(r, pos, 500)}건')

    print('\n[2-1] 0시 정각 공개 88건: 미국 동부 시각으로 바꾸면')
    allE = [e for e in db['public.episodes'] if e['release_at']]
    byc = defaultdict(list)
    for e in allE: byc[e['show_trackid']].append(e)
    mid = [e for e in allE if pq.ts(e['release_at']).strftime('%H:%M:%S') == '00:00:00']
    usual, odd = [], []
    for e in mid:
        v = byc[e['show_trackid']]
        et = Counter(pq.ts(x['release_at']).astimezone(ET).strftime('%H:%M') for x in v)
        mine = pq.ts(e['release_at']).astimezone(ET).strftime('%H:%M')
        (usual if et[mine] / len(v) >= 0.10 else odd).append(e)
    print(f'  {len(mid)}건 중 {len(usual)}건은 동부 시각으로 그 채널이 늘 올리는 시각(채널 에피소드의 10% 이상)과 같다. 서머타임으로 UTC 시각이 23시와 0시를 오간 것')
    tcg = next(k for k, v in name.items() if v.startswith('True Crime Garage'))
    w = Counter((pq.ts(x['release_at']).strftime('%H:%M'), '11~3월' if pq.ts(x['release_at']).month in (11, 12, 1, 2, 3) else '4~10월') for x in byc[tcg])
    print(f'  예: True Crime Garage UTC 시각과 달: ' + ', '.join(f'{a} {b} {n}개' for (a, b), n in w.most_common(4)))
    oc = Counter(name[e['show_trackid']] for e in odd)
    print(f'  나머지 {len(odd)}건은 그 채널에서 드문 시각: ' + ', '.join(f'{k[:28]} {n}' for k, n in oc.most_common(5)))
    whc = next(k for k, v in name.items() if v.startswith('What Healthy Couples'))
    wy = Counter(pq.ts(e['release_at']).year for e in odd if e['show_trackid'] == whc)
    ay = Counter(pq.ts(e['release_at']).year for e in byc[whc])
    print(f'  What Healthy Couples: 0시 정각 {dict(sorted(wy.items()))} / 전체 {dict(sorted(ay.items()))}')

    print('\n[2-2] 공개 시각 특징을 UTC 대신 미국 동부 시각으로 다시 만들면 (서머타임 제거)')
    X2 = X.copy()
    for k, v in defaultdict(list, {k: [i for i, e in enumerate(E) if e['show_trackid'] == k] for k in set(groups)}).items():
        hrs = np.array([E[i]['_t'].astimezone(ET).hour + E[i]['_t'].minute / 60 for i in v])
        ang = np.radians(hrs * 15)
        mh = (np.degrees(np.arctan2(np.sin(ang).sum(), np.cos(ang).sum())) / 15) % 24
        d = np.abs(hrs - mh); d = np.minimum(d, 24 - d)
        X2[v, 5] = d / 12
    s2 = scores(X2)
    r1, r2 = ranks(s_if), ranks(s2)
    top1 = [i for i in np.argsort(-s_if)[:200]]
    top2 = [i for i in np.argsort(-s2)[:200]]
    m1 = sum(1 for i in top1 if E[i]['_t'].strftime('%H:%M:%S') == '00:00:00')
    m2 = sum(1 for i in top2 if E[i]['_t'].strftime('%H:%M:%S') == '00:00:00')
    print(f'  상위 200개 안의 0시 정각 에피소드: UTC {m1}개 → 동부 시각 {m2}개. 실제 오류 상위 200개 안: {within(r1, pos, 200)} → {within(r2, pos, 200)}')

    print('\n[2-3] 모델이 올린 짧은 회차 3건 (The Growth Guide)')
    gg = next(k for k, v in name.items() if v.startswith('The Growth Guide'))
    d = sorted(int(x['duration_ms']) / 60000 for x in byc[gg] if x['duration_ms'])
    note = next((x['description'] for x in byc[gg] if 'looks a lot shorter' in (x['description'] or '')), '')
    print(f'  이 채널 {len(d)}개 중 10분 미만 {sum(x < 10 for x in d)}개, 중앙값 {statistics.median(d):.0f}분. '
          f'짧은 회차를 정기적으로 낸다. 설명에 직접 적은 회차도 있음: "{note[:70]}"')

    print('\n[3] 몇 건을 보면 몇 건을 잡나 (실제 오류 26건 기준)')
    rule_hits = {i for i, x in enumerate(ids) if x in flagged}
    caught_rule = sum(1 for i in pos if i in rule_hits)
    print(f'  규칙만: 걸린 에피소드 {len(rule_hits)}개를 보면 {caught_rule}건 (나머지는 빈 칸·중복처럼 특징이 없는 행)')
    for K in (50, 200):
        top = set(np.argsort(-s_if)[:K])
        both = rule_hits | top
        print(f'  규칙 + 모델 상위 {K}개: {len(both)}개를 보면 {sum(1 for i in pos if i in both)}건, '
              f'모델이 더한 {len(top - rule_hits)}개 중 실제 오류 {sum(1 for i in pos if i in top - rule_hits)}건')


if __name__ == '__main__':
    main()
