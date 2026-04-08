import urllib.request, json

BASE = 'http://localhost:8000'
tasks = ['basic_day_planning', 'constraint_aware_planning', 'adaptive_replanning']

for task in tasks:
    # Reset
    req = urllib.request.Request(
        BASE + '/reset',
        data=json.dumps({'task': task}).encode(),
        headers={'Content-Type': 'application/json'},
        method='POST'
    )
    sid = json.loads(urllib.request.urlopen(req).read())['session_id']

    # Commit
    req2 = urllib.request.Request(
        BASE + '/step',
        data=json.dumps({
            'session_id': sid,
            'action': {'tool': 'Env.commit_plan', 'params': {}}
        }).encode(),
        headers={'Content-Type': 'application/json'},
        method='POST'
    )
    urllib.request.urlopen(req2)

    # Grade
    grade_data = json.loads(
        urllib.request.urlopen(BASE + f'/grade?session_id={sid}').read()
    )

    # ✅ FIX HERE
    score = grade_data.get('summary', {}).get('score')

    if score is None:
        print(f'FAIL: {task} -> score missing ❌')
        continue

    status = 'PASS' if 0.0 <= score <= 1.0 else 'FAIL'
    print(f'{status}: {task} -> score={score:.4f}')