"""Round 28 (Paul, 30 Nov 2026): the embedding of every text, computed once and saved.

From round 28 the likelihood of a situation under a schema is placed on the embedding itself (schema_recognition.py), so
the vectors are needed and not only their similarities to the topics.  This file embeds every text of the worked examples
with the two sentence-embedding models and writes out/embeddings_<model>.npz (unit vectors) and out/embeddings_texts.json
(the texts, in the order of the rows).  It is the only script that needs the sentence-transformers package; every other
script reads the saved vectors through load().  Texts already saved are not embedded again.

Run:  ~/.venvs/wm_embed/bin/python schema_embed.py      (sentence-transformers 6.3.0; downloads the two models on first use)
"""
import json, pathlib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent; OUT = HERE / "out"
MODELS = ["sentence-transformers/all-mpnet-base-v2", "sentence-transformers/all-MiniLM-L6-v2"]      # primary, robustness
TEXTS = OUT / "embeddings_texts.json"
npz = lambda m: OUT / f"embeddings_{m.split('/')[-1]}.npz"


def all_texts():
    """Every text used anywhere: topics, described situations, new situations, the elements of tasks and of schemas."""
    import schema_features as F, schema_content as SC, rr_general_schema as G
    t = list(F.TOPICS.values()) + [x for v in F.EXEMPLARS.values() for x in v] + list(F.SITUATIONS.values()) + list(G.EXTRA) + list(G.NEW.values())
    for S in SC.SCHEMAS.values():
        if S["start"]: t.append(S["start"])
        t += [o["text"] for o in S["outcomes"].values()] + list(S["actions"].values())
    t += [SC.PARTY["start"]] + list(SC.PARTY["actions"].values()) + list(SC.PARTY["outcomes"].values())
    try:
        import schema_recognition as SR; t += SR.extra_texts()
    except ImportError: pass
    import schema_parse as SP; t += SP.texts()      # round 72: the elements into which every description is parsed
    import rr_schema_sets as RSS; t += RSS.texts()  # round 82: the states and statements of the recovery test of S12 (Figure 5 of the main text)
    seen, out = set(), []
    for x in t:
        if x not in seen: seen.add(x); out.append(x)
    return out


def load(model=0):
    """A function text -> unit vector for one embedding model (0: primary; 1: robustness), from the saved file."""
    name = MODELS[model] if isinstance(model, int) else model
    texts = json.load(open(TEXTS)); E = np.load(npz(name))["E"]; ix = {t: i for i, t in enumerate(texts)}
    def e(t):
        if isinstance(t, str): return E[ix[t]]
        return np.stack([E[ix[x]] for x in t])
    e.dim = E.shape[1]
    return e


def main():
    import os, warnings
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false"); os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1"); warnings.filterwarnings("ignore")
    os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")      # round 72: the two models are cached on this machine; nothing is sent or fetched
    from sentence_transformers import SentenceTransformer
    want = all_texts(); have = json.load(open(TEXTS)) if TEXTS.exists() else []
    new = [t for t in want if t not in set(have)]; texts = have + new
    for name in MODELS:
        old = np.load(npz(name))["E"] if npz(name).exists() and have else None
        if new or old is None:
            m = SentenceTransformer(name); enc = m.encode(new if old is not None else texts, normalize_embeddings=True)
            E = np.vstack([old, enc]) if old is not None else enc
            np.savez_compressed(npz(name), E=E.astype(np.float32))
        print(name.split("/")[-1], np.load(npz(name))["E"].shape, "new texts:", len(new))
    json.dump(texts, open(TEXTS, "w"), indent=0, ensure_ascii=False)


if __name__ == "__main__":
    main()
