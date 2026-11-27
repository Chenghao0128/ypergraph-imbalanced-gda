"""E46: balanced-center-task audit on Airport Europe->USA."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import random

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
E45 = next(ROOT.parent.glob("E45_*"))
spec = importlib.util.spec_from_file_location("e45run", E45 / "run.py")
e45 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e45)
m = e45.m
e40 = e45.e40
torch.set_num_threads(4)

TASK = "airport_europe_to_airport_usa"
VARIANTS = ["balanced_continuation", "joint_top5_inverse_ce"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(seed, variant):
    out = ROOT / TASK / f"{variant}_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "outputs.npz").exists():
        print("ALREADY_COMPLETE", TASK, seed, variant, flush=True)
        return
    random.seed(4700 + seed)
    np.random.seed(4700 + seed)
    torch.manual_seed(4700 + seed)
    source, target, graph, rebuilt = e45.data()
    encoder, classifier, initial_hash = e45.new_model(graph, rebuilt, seed)
    base_checkpoint = E45 / TASK / f"base_seed{seed}" / "checkpoint_0200.pt"
    checkpoint = torch.load(base_checkpoint, weights_only=False)
    encoder.load_state_dict(checkpoint["encoder"])
    classifier.load_state_dict(checkpoint["classifier"])
    base_hash = sha(base_checkpoint)
    weights = torch.bincount(source["y"]).float().reciprocal()
    weights = weights / weights.mean()

    source_pool = e40.pool(source["x"], out / "source_pool_top10.npz")
    target_pool = e40.pool(target["x"], out / "target_pool_top10.npz")
    source_binary = e40.operator(source["edges"], len(source["y"]), source_pool, False, out / "source_binary_B.npz")
    source_top5 = e40.operator(source["edges"], len(source["y"]), source_pool, True, out / "source_top5_B.npz")
    target_binary = e40.operator(target["edges"], len(target["y"]), target_pool, False, out / "target_binary_B.npz")
    target_top5 = e40.operator(target["edges"], len(target["y"]), target_pool, True, out / "target_top5_B.npz")

    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(classifier.parameters()), lr=0.001, weight_decay=0.001)
    source_data = m.source_data(graph, rebuilt)
    anchors = [m.sampling_anchor_nodes(source_data, 200, value) for value in (False, True)]
    history = []
    for epoch in range(1, 51):
        encoder.train()
        classifier.train()
        optimizer.zero_grad()
        if variant == "balanced_continuation":
            local_s, local_t, global_s, global_t = m.encode_views(encoder, classifier, graph, 200 + epoch, "baseline")
            ce = F.cross_entropy(classifier(global_s), source["y"], weight=weights)
            cb = m.cross_branch_prototype_contrastive_loss(*anchors, local_s, global_s, source["y"], source["full_counts"], 0.5)
            cd = m.cross_domain_contrastive_loss(*anchors, local_s, global_s, local_t + global_t, source["y"])
            formal_path = "global_logits"
        else:
            local_s = encoder(graph["source_x"], graph["source_edges"], "source", False, "cpu", use_ppmi=False)
            local_t = encoder(graph["target_x"], graph["target_edges"], "target", False, "cpu", use_ppmi=False)
            structure_s = e40.representation(encoder, source_top5, "source")
            structure_t = e40.representation(encoder, target_top5, "target")
            ce = F.cross_entropy(classifier(structure_s), source["y"], weight=weights)
            cb = m.cross_branch_prototype_contrastive_loss(*anchors, local_s, structure_s, source["y"], source["full_counts"], 0.5)
            cd = m.cross_domain_contrastive_loss(*anchors, local_s, structure_s, local_t + structure_t, source["y"])
            formal_path = "top5"
        loss = ce + cb + cd
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        history.append(dict(epoch=epoch, loss=float(loss.detach()), ce=float(ce.detach()), cb=float(cb.detach()), cd=float(cd.detach())))
        if epoch % 10 == 0:
            print("TRAIN", seed, variant, epoch, round(float(loss.detach()), 4), flush=True)
        if epoch in (25, 50):
            torch.save(
                dict(encoder=encoder.state_dict(), classifier=classifier.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch, history=history, initial_hash=initial_hash, base_checkpoint_hash=base_hash),
                out / f"checkpoint_{epoch:04d}.pt",
            )
    encoder.eval()
    classifier.eval()
    with torch.no_grad():
        global_logits = classifier(encoder(graph["target_x"], graph["target_edges"], "target", False, "cpu"))
        binary_logits = classifier(e40.representation(encoder, target_binary, "target"))
        top5_logits = classifier(e40.representation(encoder, target_top5, "target"))
    np.savez_compressed(
        out / "outputs.npz",
        target_y=target["y"].numpy(),
        source_counts=torch.bincount(source["y"]).numpy(),
        global_logits=global_logits.numpy(),
        binary=binary_logits.numpy(),
        top5=top5_logits.numpy(),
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
        class_weights=weights.tolist(),
        formal_path=formal_path,
        initial_hash=initial_hash,
        base_checkpoint_sha256=base_hash,
        source_indices_sha256=m.tensor_hash(source["indices"]),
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
    run(args.seed, args.variant)
