"""E45: reverse-direction three-seed replication of member-selection attribution."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import random
import sys

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
E22 = next(PARENT.glob("E22_*"))
E33 = next(PARENT.glob("E33_*"))
E34 = next(PARENT.glob("E34_*"))
E40 = next(PARENT.glob("E40_*"))
sys.path.insert(0, str(E22))
import common as m

spec34 = importlib.util.spec_from_file_location("e34study", E34 / "study.py")
e34 = importlib.util.module_from_spec(spec34)
spec34.loader.exec_module(e34)
spec40 = importlib.util.spec_from_file_location("e40run", E40 / "run.py")
e40 = importlib.util.module_from_spec(spec40)
spec40.loader.exec_module(e40)
torch.set_num_threads(4)

TASK = "airport_europe_to_airport_usa"
VARIANTS = ["base", "joint_random5", "joint_top5"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def data():
    source = torch.load(E33 / "prepared" / "airport_europe_if10.pt", weights_only=False)
    target = torch.load(E33 / "prepared" / "airport_usa_full.pt", weights_only=False)
    graph = {}
    for side, domain in (("source", source), ("target", target)):
        graph.update(
            {
                side + "_x": domain["x"],
                side + "_y": domain["y"] if side == "source" else torch.zeros(len(domain["y"]), dtype=torch.long),
                side + "_edges": domain["edges"],
                side + "_global_edges": domain["global_edges"],
                side + "_global_norm": domain["global_norm"],
            }
        )
    rebuilt = dict(edges=source["global_edges"], norm=source["global_norm"])
    return source, target, graph, rebuilt


def new_model(graph, rebuilt, seed):
    encoder, classifier = m.new_model(graph, rebuilt, None, seed=seed)
    initial_hash = m.parameter_hash(encoder, classifier)
    encoder.compensation_layers = torch.nn.ModuleList(
        [e34.ScaledCompensation(layer, 0.1) for layer in encoder.compensation_layers]
    )
    return encoder, classifier, initial_hash


def random_operator(edges, n, rng_seed, matrix_path, members_path):
    if matrix_path.exists() and members_path.exists():
        return m.core.sparse_tensor(sp.load_npz(matrix_path))
    rng = np.random.default_rng(rng_seed)
    universe = np.arange(n)
    members = np.empty((n, 5), dtype=np.int64)
    for i in range(n):
        members[i] = rng.choice(universe[universe != i], size=5, replace=False)
    np.savez_compressed(members_path, members=members, rng_seed=rng_seed)
    groups = {tuple(sorted((int(a), int(b)))) for a, b in edges.T if int(a) != int(b)}
    groups.update(tuple(sorted((i, *map(int, row)))) for i, row in enumerate(members))
    covered = {v for group in groups for v in group}
    groups.update((i,) for i in range(n) if i not in covered)
    groups = sorted(groups)
    rr = [v for group in groups for v in group]
    cc = np.repeat(np.arange(len(groups)), list(map(len, groups)))
    h = sp.csr_matrix((np.ones(len(rr), dtype="float32"), (rr, cc)), shape=(n, len(groups)))
    b = sp.diags(np.asarray(h.sum(1)).ravel() ** -0.5) @ h @ sp.diags(np.asarray(h.sum(0)).ravel() ** -0.5)
    sp.save_npz(matrix_path, b.tocsr())
    return m.core.sparse_tensor(b.tocsr())


def train_base(seed):
    out = ROOT / TASK / f"base_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "outputs.npz").exists():
        print("ALREADY_COMPLETE", TASK, seed, "base", flush=True)
        return
    random.seed(4500 + seed)
    np.random.seed(4500 + seed)
    torch.manual_seed(4500 + seed)
    source, target, graph, rebuilt = data()
    encoder, classifier, initial_hash = new_model(graph, rebuilt, seed)
    optimizer = torch.optim.Adam(
        [p for module in (encoder, classifier) for p in module.parameters() if p.requires_grad],
        lr=0.01,
        weight_decay=0.001,
    )
    source_data = m.source_data(graph, rebuilt)
    anchors = [m.sampling_anchor_nodes(source_data, 200, value) for value in (False, True)]
    history = []
    for epoch in range(1, 201):
        encoder.train()
        classifier.train()
        optimizer.zero_grad()
        local_s, local_t, global_s, global_t = m.encode_views(encoder, classifier, graph, epoch, "baseline")
        ce = F.cross_entropy(classifier(global_s), source["y"])
        cb = m.cross_branch_prototype_contrastive_loss(
            *anchors, local_s, global_s, source["y"], source["full_counts"], 0.5
        )
        cd = m.cross_domain_contrastive_loss(
            *anchors, local_s, global_s, local_t + global_t, source["y"]
        )
        loss = ce + cb + cd
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        history.append(dict(epoch=epoch, loss=float(loss.detach()), ce=float(ce.detach()), cb=float(cb.detach()), cd=float(cd.detach())))
        if epoch % 25 == 0:
            print("TRAIN_BASE", seed, epoch, round(float(loss.detach()), 4), flush=True)
        if epoch in (100, 200):
            torch.save(
                dict(
                    encoder=encoder.state_dict(),
                    classifier=classifier.state_dict(),
                    optimizer=optimizer.state_dict(),
                    epoch=epoch,
                    history=history,
                    initial_hash=initial_hash,
                ),
                out / f"checkpoint_{epoch:04d}.pt",
            )
    encoder.eval()
    classifier.eval()
    with torch.no_grad():
        logits = classifier(encoder(graph["target_x"], graph["target_edges"], "target", False, "cpu"))
    np.savez_compressed(
        out / "outputs.npz",
        target_y=target["y"].numpy(),
        source_counts=torch.bincount(source["y"]).numpy(),
        global_logits=logits.numpy(),
    )
    protocol = dict(
        task=TASK,
        seed=seed,
        variant="base",
        source="airport_europe",
        target="airport_usa",
        IF=10,
        compensation_scale=0.1,
        epochs=200,
        lr=0.01,
        initial_hash=initial_hash,
        source_indices_sha256=m.tensor_hash(source["indices"]),
        target_labels_usage="final evaluation only",
        run_sha256=sha(__file__),
    )
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print("COMPLETE", TASK, seed, "base", flush=True)


def train_joint(seed, variant):
    base_out = ROOT / TASK / f"base_seed{seed}"
    if not (base_out / "checkpoint_0200.pt").exists():
        raise FileNotFoundError("base checkpoint must finish first")
    out = ROOT / TASK / f"{variant}_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "outputs.npz").exists():
        print("ALREADY_COMPLETE", TASK, seed, variant, flush=True)
        return
    random.seed(4600 + seed)
    np.random.seed(4600 + seed)
    torch.manual_seed(4600 + seed)
    source, target, graph, rebuilt = data()
    encoder, classifier, initial_hash = new_model(graph, rebuilt, seed)
    checkpoint = torch.load(base_out / "checkpoint_0200.pt", weights_only=False)
    encoder.load_state_dict(checkpoint["encoder"])
    classifier.load_state_dict(checkpoint["classifier"])
    base_checkpoint_hash = sha(base_out / "checkpoint_0200.pt")

    source_pool = e40.pool(source["x"], out / "source_pool_top10.npz")
    target_pool = e40.pool(target["x"], out / "target_pool_top10.npz")
    source_binary = e40.operator(source["edges"], len(source["y"]), source_pool, False, out / "source_binary_B.npz")
    source_top5 = e40.operator(source["edges"], len(source["y"]), source_pool, True, out / "source_top5_B.npz")
    target_binary = e40.operator(target["edges"], len(target["y"]), target_pool, False, out / "target_binary_B.npz")
    target_top5 = e40.operator(target["edges"], len(target["y"]), target_pool, True, out / "target_top5_B.npz")
    source_random5 = random_operator(source["edges"], len(source["y"]), 46100 + seed, out / "source_random5_B.npz", out / "source_random5_members.npz")
    target_random5 = random_operator(target["edges"], len(target["y"]), 46200 + seed, out / "target_random5_B.npz", out / "target_random5_members.npz")

    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(classifier.parameters()), lr=0.001, weight_decay=0.001)
    source_data = m.source_data(graph, rebuilt)
    anchors = [m.sampling_anchor_nodes(source_data, 200, value) for value in (False, True)]
    history = []
    for epoch in range(1, 51):
        encoder.train()
        classifier.train()
        optimizer.zero_grad()
        local_s = encoder(graph["source_x"], graph["source_edges"], "source", False, "cpu", use_ppmi=False)
        local_t = encoder(graph["target_x"], graph["target_edges"], "target", False, "cpu", use_ppmi=False)
        if variant == "joint_top5":
            structure_s = e40.representation(encoder, source_top5, "source")
            structure_t = e40.representation(encoder, target_top5, "target")
        else:
            structure_s = e40.representation(encoder, source_random5, "source")
            structure_t = e40.representation(encoder, target_random5, "target")
        ce = F.cross_entropy(classifier(structure_s), source["y"])
        cb = m.cross_branch_prototype_contrastive_loss(
            *anchors, local_s, structure_s, source["y"], source["full_counts"], 0.5
        )
        cd = m.cross_domain_contrastive_loss(
            *anchors, local_s, structure_s, local_t + structure_t, source["y"]
        )
        loss = ce + cb + cd
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        history.append(dict(epoch=epoch, loss=float(loss.detach()), ce=float(ce.detach()), cb=float(cb.detach()), cd=float(cd.detach())))
        if epoch % 10 == 0:
            print("TRAIN_JOINT", seed, variant, epoch, round(float(loss.detach()), 4), flush=True)
        if epoch in (25, 50):
            torch.save(
                dict(encoder=encoder.state_dict(), classifier=classifier.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch, history=history, initial_hash=initial_hash, base_checkpoint_hash=base_checkpoint_hash),
                out / f"checkpoint_{epoch:04d}.pt",
            )
    encoder.eval()
    classifier.eval()
    with torch.no_grad():
        global_logits = classifier(encoder(graph["target_x"], graph["target_edges"], "target", False, "cpu"))
        binary_logits = classifier(e40.representation(encoder, target_binary, "target"))
        top5_logits = classifier(e40.representation(encoder, target_top5, "target"))
        random5_logits = classifier(e40.representation(encoder, target_random5, "target"))
    np.savez_compressed(
        out / "outputs.npz",
        target_y=target["y"].numpy(),
        source_counts=torch.bincount(source["y"]).numpy(),
        global_logits=global_logits.numpy(),
        binary=binary_logits.numpy(),
        top5=top5_logits.numpy(),
        random5=random5_logits.numpy(),
    )
    protocol = dict(
        task=TASK,
        seed=seed,
        variant=variant,
        source="airport_europe",
        target="airport_usa",
        IF=10,
        compensation_scale=0.1,
        epochs=50,
        lr=0.001,
        initial_hash=initial_hash,
        base_checkpoint_sha256=base_checkpoint_hash,
        source_indices_sha256=m.tensor_hash(source["indices"]),
        formal_path="top5" if variant == "joint_top5" else "random5",
        target_labels_usage="final evaluation only",
        run_sha256=sha(__file__),
    )
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print("COMPLETE", TASK, seed, variant, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=[0, 1, 2], required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    args = parser.parse_args()
    if args.variant == "base":
        train_base(args.seed)
    else:
        train_joint(args.seed, args.variant)
