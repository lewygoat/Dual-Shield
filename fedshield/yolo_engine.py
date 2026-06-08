import numpy as np
import torch

from .yolo_model import build_yolo, make_batch
from .yolo_metrics import evaluate_map, evaluate_asr
from .aggregate import Aggregator
from .attacks import apply_update_attack
from .guards import RunGuard, GuardError


def _iter_batches(images, targets, batch_size, rng):
    idx = rng.permutation(len(images))
    for i in range(0, len(images), batch_size):
        sel = idx[i:i + batch_size]
        yield [images[j] for j in sel], [targets[j] for j in sel]


def local_train(global_state, client, cfg, device):
    net = build_yolo(cfg, device)
    net.load_state_dict(global_state)
    net.train()
    opt = torch.optim.SGD(net.parameters(), lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(cfg.seed)
    last_loss = 0.0
    for _ in range(cfg.local_epochs):
        for imgs, tgts in _iter_batches(client["images"], client["targets"], cfg.batch_size, rng):
            batch = make_batch(imgs, tgts, device)
            loss, _ = net.loss(batch)
            opt.zero_grad()
            loss.sum().backward()
            opt.step()
            last_loss = float(loss.sum().detach())
    new_state = net.state_dict()
    update = {k: (new_state[k] - global_state[k]).cpu()
              for k in new_state if new_state[k].is_floating_point()}
    return update, last_loss, len(client["images"])


def run(cfg, clients, class_counts, testsets, logger=print):
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    guard = RunGuard(cfg)
    guard.check_partition(class_counts)
    kl = guard.partition_drift_kl(class_counts)
    logger(f"[partition] worst client-vs-global KL = {kl:.3f} (threshold {cfg.guard_drift_kl})")
    if kl > cfg.guard_drift_kl:
        raise GuardError(f"partition drift KL {kl:.3f} exceeds {cfg.guard_drift_kl}")

    global_model = build_yolo(cfg, device)
    if hasattr(global_model, "_transfer"):
        logger(f"[init] yolov8n transfer-loaded {global_model._transfer} tensors")
    global_state = global_model.state_dict()
    agg = Aggregator(cfg)
    select_rng = np.random.default_rng(cfg.seed + 100)
    prev_global_update = None

    history = []
    for rnd in range(cfg.rounds):
        chosen = sorted(select_rng.choice(cfg.num_clients, size=cfg.clients_per_round, replace=False).tolist())
        updates, sizes, losses = [], [], []
        for cid in chosen:
            update, loss, size = local_train(global_state, clients[cid], cfg, device)
            update = apply_update_attack(update, clients[cid]["malicious"], cfg, prev_global_update)
            guard.check_loss(cid, loss)
            guard.check_update(cid, update)
            updates.append(update)
            sizes.append(size)
            losses.append(loss)
        agg_update, diag = agg.aggregate(chosen, updates, sizes, t=rnd, T=cfg.rounds)
        prev_global_update = agg_update
        sims = diag["sims"]
        global_state = {k: (global_state[k] + agg_update[k].to(device)) if k in agg_update else global_state[k]
                        for k in global_state}
        global_model.load_state_dict(global_state)

        record = {
            "round": rnd,
            "loss": float(np.mean(losses)),
            "selected_clients": chosen,
            "sampling_rate": cfg.clients_per_round / cfg.num_clients,
            "sims": [float(s) for s in sims],
            "weights": [float(w) for w in diag["weights"]],
            "sigma_per_client": [float(s) for s in diag["sigmas"]],
            "eps_per_client": [float(e) for e in diag["eps"]],
            "reputation_selected": [float(r) for r in diag["reputation"]],
            "reputation_all": [float(r) for r in agg.reputation],
            "clip_C": float(cfg.adp_clip),
        }
        if (rnd + 1) % cfg.eval_every == 0 or rnd == cfg.rounds - 1:
            cda = evaluate_map(global_model, *testsets["clean"], cfg)
            asr = evaluate_asr(global_model, *testsets["trigger"], cfg) if testsets["trigger"][0] else 0.0
            record["CDA"] = cda
            record["ASR"] = asr
            guard.check_metric(rnd, cda)
            logger(f"[round {rnd:03d}] loss={record['loss']:.4f} CDA={cda:.4f} ASR={asr:.4f} "
                   f"sims=[{min(sims):.2f},{max(sims):.2f}]")
        history.append(record)
    return global_model, history
