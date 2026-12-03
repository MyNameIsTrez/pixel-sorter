exec(open('/home/trez/.claude/jobs/5587da18/tmp/cam/warm.py').read().split('for att in')[0])

def run(a, N, seed, extra=[]):
    np.save(T+'in.npy', a)
    subprocess.run([B+'pixel-sorter-cuda', T+'in.npy', T+'out.npy', '-k', '15', '-s', '100000', '--seed', str(seed),
                    '--max-attempted-swaps', str(N)] + extra, check=True, stdout=subprocess.DEVNULL, timeout=60)
    return np.load(T+'out.npy')

def warm_start(f, prev, frac, seed):
    px = f.reshape(-1, f.shape[2]); old = prev.reshape(-1, f.shape[2])
    s = np.empty_like(px)
    s[np.argsort(morton(old), kind='stable')] = px[np.argsort(morton(px), kind='stable')]
    if frac:
        r = np.random.default_rng(seed)
        i = r.choice(len(s), int(frac*len(s)), replace=False)
        s[i] = s[r.permutation(i)]
    return s.reshape(f.shape)

frames = [frame(i) for i in range(11)]
for N in (10_000_000, 50_000_000):
    variants = [('cold', None, []), ('warm', 0, []), ('shuffle10', 0.1, []), ('shuffle50', 0.5, [])]
    for T0 in ('100000', '1000000', '10000000'):
        variants.append((f'anneal{T0}', 0, ['--cuda-anneal-temperature', T0, '--cuda-anneal-half-life', str(N//12)]))
    for name, frac, extra in variants:
        res = []
        for seed in (1, 2):
            prev = run(frames[0], N, seed); s = []; ch = []
            for i in range(1, 11):
                start = frames[i] if frac is None else warm_start(frames[i], prev, frac, seed*100+i)
                o = run(start, N, seed+i, extra)
                s.append(score(frames[i], o))
                ch.append(np.abs(o[..., :3].astype(float)-prev[..., :3]).mean()/300)
                prev = o
            res.append((np.mean(s), s[-1], np.mean(ch)))
        print(N, name, ' | '.join(f'mean {a:.2f} last {b:.2f} change {c:.2f}' for a, b, c in res), flush=True)
