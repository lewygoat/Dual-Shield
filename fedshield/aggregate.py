import math

import torch


def _branch_vec(update, prefix):
    parts = [v.flatten() for k, v in update.items() if k.startswith(prefix)]
    return torch.cat(parts) if parts else torch.zeros(1)


def _flat(update):
    return torch.cat([v.flatten() for v in update.values()])


def _unflat(flat, ref):
    out, off = {}, 0
    for k, v in ref.items():
        n = v.numel()
        out[k] = flat[off:off + n].view_as(v)
        off += n
    return out


def cosine(a, b):
    na, nb = a.norm(), b.norm()
    if na == 0 or nb == 0:
        return 0.0
    return float(torch.dot(a, b) / (na * nb))


def _pairwise_sq_dist(flats):
    n = len(flats)
    d = torch.zeros(n, n)
    for i in range(n):
        for j in range(i + 1, n):
            v = float(((flats[i] - flats[j]) ** 2).sum())
            d[i, j] = v
            d[j, i] = v
    return d


def _krum_scores(flats, f):
    n = len(flats)
    d = _pairwise_sq_dist(flats)
    k = max(1, n - f - 2)
    scores = []
    for i in range(n):
        nbr = sorted(d[i].tolist())[1:k + 1]
        scores.append(sum(nbr))
    return scores


def _coord_median(flats):
    stacked = torch.stack(flats, dim=0)
    return stacked.median(dim=0).values


def _trimmed_mean(flats, ratio):
    stacked = torch.stack(flats, dim=0)
    n = stacked.shape[0]
    k = int(math.floor(ratio * n))
    sorted_vals, _ = stacked.sort(dim=0)
    if 2 * k >= n:
        k = max(0, (n - 1) // 2)
    kept = sorted_vals[k:n - k] if k > 0 else sorted_vals
    return kept.mean(dim=0)


def _flame_cluster(flats, eps_thr):
    n = len(flats)
    sims = torch.zeros(n, n)
    for i in range(n):
        for j in range(n):
            sims[i, j] = cosine(flats[i], flats[j])
    keep = []
    for i in range(n):
        agree = int((sims[i] > eps_thr).sum())
        if agree >= n / 2:
            keep.append(i)
    if not keep:
        keep = list(range(n))
    return keep


class Aggregator:
    def __init__(self, cfg):
        self.cfg = cfg
        self.reputation = [1.0] * cfg.num_clients
        self.prev_update = None
        self.fld_history = {cid: [] for cid in range(cfg.num_clients)}
        self.indicator_score = [0.0] * cfg.num_clients

    def _branch_scores(self, update):
        if self.prev_update is None:
            return 1.0
        scores = []
        for pfx in self.cfg.head_branches:
            scores.append(cosine(_branch_vec(update, pfx), _branch_vec(self.prev_update, pfx)))
        return sum(scores) / len(scores)

    def aggregate(self, client_ids, updates, data_sizes, t=0, T=1):
        method = self.cfg.aggregator
        n = len(updates)
        weights = [float(s) for s in data_sizes]

        sims = [self._branch_scores(u) for u in updates]
        diagnostics_extra = {}

        if method in ("cgf", "fedshield"):
            mu = sum(sims) / n
            var = sum((s - mu) ** 2 for s in sims) / n
            sigma = math.sqrt(var)
            thr = mu - self.cfg.cgf_lambda * sigma
            weights = [w * (0.1 if s < thr else 1.0) for w, s in zip(weights, sims)]

        if method in ("hra", "fedshield"):
            lo, hi = min(sims), max(sims)
            for cid, s in zip(client_ids, sims):
                snorm = (s - lo) / (hi - lo) if hi > lo else 1.0
                self.reputation[cid] = self.cfg.hra_beta * self.reputation[cid] + (1 - self.cfg.hra_beta) * snorm
            weights = [w * self.reputation[cid] for w, cid in zip(weights, client_ids)]

        if method == "krum":
            flats = [_flat(u) for u in updates]
            scores = _krum_scores(flats, self.cfg.krum_f)
            chosen = int(min(range(n), key=lambda i: scores[i]))
            agg = {k: updates[chosen][k].clone() for k in updates[chosen]}
            self.prev_update = agg
            return agg, self._pack(sims, weights, [0.0] * n, [0.0] * n, client_ids, krum_chosen=chosen)

        if method == "multi_krum":
            flats = [_flat(u) for u in updates]
            scores = _krum_scores(flats, self.cfg.krum_f)
            m = min(self.cfg.multi_krum_m, n)
            order = sorted(range(n), key=lambda i: scores[i])[:m]
            weights = [0.0] * n
            for i in order:
                weights[i] = 1.0

        if method == "median":
            flats = [_flat(u) for u in updates]
            med = _coord_median(flats)
            agg = _unflat(med, updates[0])
            self.prev_update = agg
            return agg, self._pack(sims, [1.0] * n, [0.0] * n, [0.0] * n, client_ids)

        if method == "trimmed_mean":
            flats = [_flat(u) for u in updates]
            tm = _trimmed_mean(flats, self.cfg.trimmed_ratio)
            agg = _unflat(tm, updates[0])
            self.prev_update = agg
            return agg, self._pack(sims, [1.0] * n, [0.0] * n, [0.0] * n, client_ids)

        if method == "flame":
            flats = [_flat(u) for u in updates]
            keep = _flame_cluster(flats, self.cfg.flame_cluster_eps)
            norms = [float(flats[i].norm()) for i in keep]
            median_norm = float(torch.tensor(norms).median())
            bound = min(median_norm, self.cfg.flame_norm_bound)
            sigmas = [0.0] * n
            new_updates = list(updates)
            for i in keep:
                scale = bound / (norms[keep.index(i)] + 1e-12)
                scale = min(1.0, scale)
                clipped = {k: v * scale for k, v in updates[i].items()}
                noise_sigma = self.cfg.flame_noise_sigma * bound
                noisy = {k: v + torch.randn_like(v) * noise_sigma for k, v in clipped.items()}
                new_updates[i] = noisy
                sigmas[i] = noise_sigma
            updates = new_updates
            weights = [1.0 if i in keep else 0.0 for i in range(n)]
            diagnostics_extra["flame_keep"] = keep

        if method == "fldetector":
            flats = [_flat(u) for u in updates]
            anomalies = []
            for idx, cid in enumerate(client_ids):
                hist = self.fld_history[cid]
                hist.append(flats[idx].clone())
                if len(hist) > self.cfg.fldetector_window:
                    hist.pop(0)
                if len(hist) >= 3:
                    deltas = [hist[k] - hist[k - 1] for k in range(1, len(hist))]
                    norms = torch.tensor([d.norm() for d in deltas])
                    mu_n = float(norms.mean())
                    sd_n = float(norms.std() + 1e-6)
                    z = (float(deltas[-1].norm()) - mu_n) / sd_n
                    if z > self.cfg.fldetector_thresh:
                        anomalies.append(idx)
            weights = [0.0 if i in anomalies else float(data_sizes[i]) for i in range(n)]
            diagnostics_extra["fld_anomalies"] = anomalies

        if method == "flip":
            flats = [_flat(u) for u in updates]
            if t < self.cfg.flip_warmup or self.prev_update is None:
                weights = [float(s) for s in data_sizes]
            else:
                prev_flat = _flat(self.prev_update)
                cos_vals = [cosine(f, prev_flat) for f in flats]
                weights = [w if c > self.cfg.flip_thresh else w * 0.1
                           for w, c in zip(data_sizes, cos_vals)]
            diagnostics_extra["flip_used"] = t >= self.cfg.flip_warmup

        if method == "backdoor_indicator":
            flats = [_flat(u) for u in updates]
            ent = []
            for f in flats:
                prob = torch.softmax(f.abs() / (f.abs().mean() + 1e-9), dim=0)
                e = float(-(prob * (prob + 1e-12).log()).sum())
                e_norm = e / math.log(prob.numel())
                ent.append(e_norm)
            for idx, cid in enumerate(client_ids):
                self.indicator_score[cid] = 0.9 * self.indicator_score[cid] + 0.1 * ent[idx]
            weights = [data_sizes[i] if ent[i] >= self.cfg.indicator_entropy_thresh else data_sizes[i] * 0.1
                       for i in range(n)]
            diagnostics_extra["indicator_entropy"] = ent

        sigmas, eps_used = [0.0] * n, [0.0] * n
        if self.cfg.adp_enabled and method != "flame":
            new_updates = []
            for i, (u, cid) in enumerate(zip(updates, client_ids)):
                noisy, sig, eps = self._add_dp_noise(u, self.reputation[cid], t, T)
                new_updates.append(noisy)
                sigmas[i] = sig
                eps_used[i] = eps
            updates = new_updates

        total = sum(weights)
        if total <= 0:
            weights = [1.0] * n
            total = float(n)
        agg = {k: torch.zeros_like(v) for k, v in updates[0].items()}
        for u, w in zip(updates, weights):
            for k in agg:
                agg[k] += u[k] * (w / total)
        self.prev_update = agg
        diag = self._pack(sims, weights, sigmas, eps_used, client_ids)
        diag.update(diagnostics_extra)
        return agg, diag

    def _pack(self, sims, weights, sigmas, eps_used, client_ids, **extra):
        rep_selected = [float(self.reputation[cid]) for cid in client_ids]
        sims_list = sims if isinstance(sims, list) else [float(sims)] * len(client_ids)
        d = {
            "sims": sims_list,
            "weights": [float(w) for w in weights],
            "sigmas": [float(s) for s in sigmas],
            "eps": [float(e) for e in eps_used],
            "reputation": rep_selected,
        }
        d.update(extra)
        return d

    def _add_dp_noise(self, update, rep, t, T):
        C = self.cfg.adp_clip
        delta = self.cfg.dp_delta
        eps_round = self.cfg.adp_eps_round
        g_rt = (0.5 + 0.5 * float(rep)) * (1.0 + 0.5 * (t / max(T - 1, 1)))
        eps_j = max(eps_round * g_rt, 1e-6)
        sigma = 2.0 * C * math.sqrt(2.0 * math.log(1.25 / delta)) / eps_j
        flat = torch.cat([v.flatten() for v in update.values()])
        norm = flat.norm()
        scale = min(1.0, C / (norm + 1e-12))
        out = {}
        for k, v in update.items():
            noise = torch.randn_like(v) * sigma
            noise = noise.clamp(-3.0 * sigma, 3.0 * sigma)
            out[k] = v * scale + noise
        return out, float(sigma), float(eps_j)
