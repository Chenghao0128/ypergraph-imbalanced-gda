"""E44: random-member attribution and class-balanced center-task audit."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import random

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
E43 = next(ROOT.parent.glob("E43_*"))
spec = importlib.util.spec_from_file_location("e43run", E43 / "run.py")
e43 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e43)
e40 = e43.e40
m = e43.m
torch.set_num_threads(4)

TASKS = ["airport_usa_to_airport_europe", "twitch_es_to_twitch_de"]
VARIANTS = [
    "joint_random5",
    "balanced_continuation",
    "joint_top5_sqrt_ce",
    "joint_top5_inverse_ce",
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def random_operator(edges, n, rng_seed, matrix_path, members_path):
    if matrix_path.exists() and members_path.exists():
        return e40.rp.base.m.core.sparse_tensor(sp.load_npz(matrix_path))
    rng = np.random.default_rng(rng_seed)
    members = np.empty((n, 5), dtype=np.int64)
    universe = np.arange(n)
    for i in range(n):
        draw = rng.choice(universe[universe != i], size=5, replace=False)
        members[i] = draw
    np.savez_compressed(members_path, members=members, rng_seed=rng_seed)
    groups = {tuple(sorted((int(a), int(b)))) for a, b in edges.T if int(a) != int(b)}
    groups.update(tuple(sorted((i, *map(int, row)))) for i, row in enumerate(members))
    covered = {v for group in groups for v in group}
    groups.update((i,) for i in range(n) if i not in covered)
    groups = sorted(groups)
    rr = [v for group in groups for v in group]
    cc = np.repeat(np.arange(len(groups)), list(map(len, groups)))
    h = sp.csr_matrix(
        (np.ones(len(rr), dtype="float32"), (rr, cc)), shape=(n, len(groups))
    )
    b = (
        sp.diags(np.asarray(h.sum(1)).ravel() ** -0.5)
        @ h
        @ sp.diags(np.asarray(h.sum(0)).ravel() ** -0.5)
    )
    sp.save_npz(matrix_path, b.tocsr())
    return e40.rp.base.m.core.sparse_tensor(b.tocsr())


def class_weights(y, variant):
    counts = torch.bincount(y).float()
    if variant == "joint_top5_sqrt_ce":
        w = counts.rsqrt()
    elif variant in ("joint_top5_inverse_ce", "balanced_continuation"):
        w = counts.reciprocal()
    else:
        return None
    return w / w.mean()


def run(task, seed, variant):
    out = ROOT / task / f"{variant}_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "outputs.npz").exists():
        print("ALREADY_COMPLETE", task, seed, variant, flush=True)
        return
    random.seed(4400 + seed)
    np.random.seed(4400 + seed)
    torch.manual_seed(4400 + seed)
    p, s, t, g, enc, clf, initial = e40.load(task, seed)
    for module in (enc, clf):
        for parameter in module.parameters():
            parameter.requires_grad_(True)

    source_pool = e40.pool(s["x"], out / "source_pool_top10.npz")
    target_pool = e40.pool(t["x"], out / "target_pool_top10.npz")
    source_binary = e40.operator(
        s["edges"], len(s["y"]), source_pool, False, out / "source_binary_B.npz"
    )
    source_top5 = e40.operator(
        s["edges"], len(s["y"]), source_pool, True, out / "source_top5_B.npz"
    )
    target_binary = e40.operator(
        t["edges"], len(t["y"]), target_pool, False, out / "target_binary_B.npz"
    )
    target_top5 = e40.operator(
        t["edges"], len(t["y"]), target_pool, True, out / "target_top5_B.npz"
    )
    source_random5 = random_operator(
        s["edges"], len(s["y"]), 44100 + seed, out / "source_random5_B.npz", out / "source_random5_members.npz"
    )
    target_random5 = random_operator(
        t["edges"], len(t["y"]), 44200 + seed, out / "target_random5_B.npz", out / "target_random5_members.npz"
    )

    optimizer = torch.optim.Adam(
        list(enc.parameters()) + list(clf.parameters()), lr=0.001, weight_decay=0.001
    )
    source_data = m.source_data(g, dict(edges=s["global_edges"], norm=s["global_norm"]))
    anchors = [m.sampling_anchor_nodes(source_data, 200, value) for value in (False, True)]
    weights = class_weights(s["y"], variant)
    history = []

    for epoch in range(1, 51):
        enc.train()
        clf.train()
        optimizer.zero_grad()
        if variant == "balanced_continuation":
            local_s, local_t, global_s, global_t = m.encode_views(
                enc, clf, g, 200 + epoch, "baseline"
            )
            center_logits = clf(global_s)
            ce = F.cross_entropy(center_logits, s["y"], weight=weights)
            cb = m.cross_branch_prototype_contrastive_loss(
                *anchors, local_s, global_s, s["y"], s["full_counts"], 0.5
            )
            cd = m.cross_domain_contrastive_loss(
                *anchors, local_s, global_s, local_t + global_t, s["y"]
            )
            formal_path = "global_logits"
        else:
            local_s = enc(g["source_x"], g["source_edges"], "source", False, "cpu", use_ppmi=False)
            local_t = enc(g["target_x"], g["target_edges"], "target", False, "cpu", use_ppmi=False)
            if variant == "joint_random5":
                structure_s = e40.representation(enc, source_random5, "source")
                structure_t = e40.representation(enc, target_random5, "target")
                formal_path = "random5"
            else:
                structure_s = e40.representation(enc, source_top5, "source")
                structure_t = e40.representation(enc, target_top5, "target")
                formal_path = "top5"
            ce = F.cross_entropy(clf(structure_s), s["y"], weight=weights)
            cb = m.cross_branch_prototype_contrastive_loss(
                *anchors, local_s, structure_s, s["y"], s["full_counts"], 0.5
            )
            cd = m.cross_domain_contrastive_loss(
                *anchors, local_s, structure_s, local_t + structure_t, s["y"]
            )
        loss = ce + cb + cd
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        history.append(
            dict(
                epoch=epoch,
                loss=float(loss.detach()),
                ce=float(ce.detach()),
                cb=float(cb.detach()),
                cd=float(cd.detach()),
            )
        )
        if epoch % 10 == 0:
            print("TRAIN", task, seed, variant, epoch, round(float(loss), 4), flush=True)
        if epoch in (25, 50):
            torch.save(
                dict(
                    encoder=enc.state_dict(),
                    classifier=clf.state_dict(),
                    optimizer=optimizer.state_dict(),
                    epoch=epoch,
                    history=history,
                    initial_hash=initial,
                ),
                out / f"checkpoint_{epoch:04d}.pt",
            )

    enc.eval()
    clf.eval()
    with torch.no_grad():
        global_logits = clf(enc(g["target_x"], g["target_edges"], "target", False, "cpu"))
        binary_logits = clf(e40.representation(enc, target_binary, "target"))
        top5_logits = clf(e40.representation(enc, target_top5, "target"))
        random5_logits = clf(e40.representation(enc, target_random5, "target"))
    np.savez_compressed(
        out / "outputs.npz",
        target_y=t["y"].numpy(),
        source_counts=torch.bincount(s["y"]).numpy(),
        global_logits=global_logits.numpy(),
        binary=binary_logits.numpy(),
        top5=top5_logits.numpy(),
        random5=random5_logits.numpy(),
    )
    identity = dict(
        task=task,
        seed=seed,
        variant=variant,
        epochs=50,
        lr=0.001,
        weight_decay=0.001,
        initial_hash=initial,
        source_indices_sha256=m.tensor_hash(s["indices"]),
        source_counts=torch.bincount(s["y"]).tolist(),
        class_weights=None if weights is None else weights.tolist(),
        formal_path=formal_path,
        random_members=5,
        target_labels_usage="final evaluation only",
        run_sha256=sha(__file__),
    )
    (out / "protocol.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")
    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print("COMPLETE", task, seed, variant, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--seed", type=int, choices=[0, 1, 2], required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    args = parser.parse_args()
    run(args.task, args.seed, args.variant)
