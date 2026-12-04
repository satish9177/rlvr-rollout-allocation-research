"""Print the Phase 6B report tables from analysis.json (no computation beyond formatting)."""

import json
import sys
from statistics import mean

ARMS = ('fixed4', 'until_mixed', 'cellskip3')
SEEDS = (84121, 84143, 84163)


def main(path):
    a = json.load(open(path, encoding='utf-8'))
    c = a['control']
    print('control greedy', c['greedy'], 'sampled', c['sampled'])
    print('\nTRAINING arm-seed: status v groups skipped outcomes sizes train qual total loop_s elapsed maxtrain maxqual grad[min,max] delta[min,max]')
    for arm in ARMS:
        for s in SEEDS:
            t = a['training'][f'{arm}-{s}']
            print(arm, s, t['status'], t['versions'], t['groups'], t['skipped'], t['outcomes'], t['group_sizes'],
                  t['update_group_sizes'], t['training_tokens'], t['qualification_tokens'], t['total_tokens'],
                  round(t['loop_s'], 1), round(t['elapsed_s'], 1), f"{t['max_train_forward_error']:.2e}",
                  f"{t['max_qualification_error']:.2e}", f"{t['max_capture_error']:.2e}",
                  [round(min(t['gradient_l2']), 3), round(max(t['gradient_l2']), 3)],
                  [round(min(t['parameter_delta_l2']), 4), round(max(t['parameter_delta_l2']), 4)],
                  {k: round(v, 1) for k, v in t['time_components'].items()})
            if arm == 'cellskip3':
                print('   visits', t['cell_visits'], 'skips', t['cell_skips'])
    print('\nENDPOINTS arm-seed-label: version tokens loop_min greedy sampled gain_g gain_s per1k permin')
    for arm in ARMS:
        for label in ('E_tok', 'E_upd'):
            rows = [a['endpoints'][f'{arm}-{s}-{label}'] for s in SEEDS]
            for s, e in zip(SEEDS, rows):
                print(arm, s, label, e['version'], e['tokens'], round(e['loop_minutes'], 2), e['greedy']['correct'],
                      e['sampled']['correct'], round(e['greedy_gain_pp'], 2), round(e['sampled_gain_pp'], 2),
                      round(e['greedy_gain_pp_per_1k_tokens'], 2),
                      None if e['greedy_gain_pp_per_loop_minute'] is None else round(e['greedy_gain_pp_per_loop_minute'], 2),
                      e['transitions_vs_control']['greedy'])
            print('   mean gain', label, round(mean(e['greedy_gain_pp'] for e in rows), 2),
                  round(mean(e['sampled_gain_pp'] for e in rows), 2))
    print('\nFAMILY greedy (control, then arm E_upd per seed)')
    for f, v in c['by_family'].items():
        print(f, v['greedy']['correct'], {arm: [a['endpoints'][f'{arm}-{s}-E_upd']['by_family'][f]['correct'] for s in SEEDS]
                                          for arm in ARMS},
              {arm: [a['endpoints'][f'{arm}-{s}-E_tok']['by_family'][f]['correct'] for s in SEEDS] for arm in ARMS})
    print('\nCOMPARISONS')
    for k, v in a['comparisons'].items():
        print(k, {x: (round(y, 3) if isinstance(y, float) else [round(z, 2) for z in y]) for x, y in v.items()})
    print('\nDECISIONS')
    print(json.dumps(a['decisions'], indent=1))
    print('\nEFFICIENCY')
    for arm, v in a['efficiency'].items():
        print(arm, {k: round(x, 3) for k, x in v.items()})


if __name__ == '__main__':
    main(sys.argv[1])
