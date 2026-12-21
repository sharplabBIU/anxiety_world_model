"""Round 21 (Paul, 29 Nov 2026): how the features x_k of a situation are obtained from text, and how a task schema
is recognized from them (Supplementary S3 step 1 and S18; Eq. 4 of the main text).

  1  Features from text.  A situation k is a text T_k (a person's description of what they fear, a scenario, the
     instructions of a task).  The feature dimensions are F topics, each a short text t_j; one of them describes
     abstract content of no personal significance.  An embedding model e(.) turns each text into a vector, and

         s_kj = cos(e(T_k), e(t_j))                         similarity of the situation to topic j
         x_kj = max(s_kj, FLOOR) / sum_j' max(s_kj', FLOOR)   its share of the situation's total similarity

     so that x_k lies on the simplex: every feature is between 0 and 1 and the features sum to 1.  The floor keeps a
     share from being exactly zero, where a Dirichlet density is zero or infinite.

  2  Recognizing a schema.  The schema of a situation is a categorical latent variable with prior p_i(c), and a
     schema generates the features of its instances from a Dirichlet distribution,

         c_k ~ Categorical(p_i(0), ..., p_i(C)),      x_k | c_k = c ~ Dirichlet(theta_c * xbar_c),

     where the profile xbar_c is the average feature vector of the schema's instances and the sharpness theta_c is the
     precision of the Dirichlet (high: a narrow schema; low: a broad one).  Similarity is the posterior p_i(c | x_k).

Running this file embeds the texts below with two sentence-embedding models and writes out/S18_features.json (cosine
similarities, features, profiles, posteriors); it needs the sentence-transformers package.  Every other script reads
that file through load() and needs only NumPy and SciPy.     Run:  python schema_features.py
"""
import json, pathlib
import numpy as np
from scipy.special import gammaln
from scipy.optimize import minimize_scalar

HERE = pathlib.Path(__file__).resolve().parent; OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
JSON = OUT / "S18_features.json"

MODELS = ["sentence-transformers/all-mpnet-base-v2", "sentence-transformers/all-MiniLM-L6-v2"]   # primary, robustness
FLOOR = 0.02                    # similarities below the floor (negative ones included) are set to it
THETA0, PRIOR0 = 30.0, 0.10     # the default schema: sharpness (broad) and prior (low)
THETA_NARROW, THETA_BROAD = 400.0, 60.0      # the two breadths of Figure 4A
THETA_DECK = 60.0               # common sharpness of the schemas of the illustrative deck (Figure 3)

# ------------------------------------------------------------------ the feature dimensions: topics
TOPICS = {   # label used in figures and tables: the text that is embedded
    "others can evaluate me":            "Other people are watching me and can judge or evaluate me.",
    "I can expose or protect myself":    "I can put myself forward and be exposed, or hold back and protect myself.",
    "rejection may follow":              "I might be rejected, ignored, or laughed at by other people.",
    "a bodily sensation signals danger": "A sensation in my body, such as a racing heart, signals that something is wrong.",
    "illness may follow":                "I might have or develop a serious illness.",
    "it recalls a past trauma":          "It reminds me of a terrible thing that happened to me in the past.",
    "abstract, neutral content":         "An abstract task with arbitrary shapes, buttons, and points that has no personal meaning.",
}
DEFAULT = "only the task described"
# ------------------------------------------------------------------ the situations a person describes, by schema (the first is the worry prompt of Figure 3A)
EXEMPLARS = {
    "social evaluation": [
        "Hours after I text a friend there is no reply, though they have read it. I could follow up or wait. If I follow up I may get a cold reply; if I wait there may still be nothing.",
        "At an office party I tell a joke to a group of colleagues and wait to see how they react.",
        "At a gathering I walk up to a group of people I barely know and try to join their conversation.",
        "I give a toast at a wedding while all the guests look at me.",
        "In a meeting I speak up with an idea and everyone turns to look at me."],
    "bodily catastrophe": [
        "My heart suddenly pounds while I am sitting on a train and I think I may be having a heart attack.",
        "I feel dizzy and short of breath in a supermarket queue and fear that I will collapse.",
        "My chest feels tight when I climb the stairs and I am sure something is wrong with my heart.",
        "Lying in bed I notice my heartbeat skipping and I am afraid it will stop."],
    "illness": [
        "I find a new mole on my arm and think it may be cancer.",
        "I am waiting for the results of a blood test and expect bad news.",
        "I have had a cough for three weeks and worry that it is something serious.",
        "The doctor's office calls and asks me to come in to discuss my scan."],
    "reminders of a trauma": [
        "A car brakes hard next to me and I am back at the moment of the crash.",
        "The smell of smoke reminds me of the fire and I freeze.",
        "I drive past the place where I was attacked.",
        "A loud bang in the street throws me back to the night it happened."],
    DEFAULT: [   # what a task that is only its instructions looks like; the same for every person
        "On each trial two abstract shapes appear on the screen. I press a key to choose one and win or lose points.",
        "I choose between two coloured boxes many times and learn which one gives more points.",
        "A row of arrows appears and I press the left or right button as fast as I can.",
        "I move a square through a grid of rooms to collect tokens."],
}
PRIOR = {"social evaluation": 0.44, "bodily catastrophe": 0.29, "illness": 0.11, "reminders of a trauma": 0.06, DEFAULT: 0.10}
# ------------------------------------------------------------------ new situations to be categorized
SITUATIONS = {
    "office party":            "I am at an office party with colleagues, deciding whether to tell a joke to the group.",
    "team dinner":             "I am at a dinner with my team from work, deciding whether to join in the banter.",
    "neighborhood BBQ":        "I am at a neighborhood barbecue, chatting with neighbors I know a little.",
    "seminar Q&A":             "I am in the audience at a seminar, deciding whether to ask a question at the end.",
    "family lunch":            "I am having lunch at home with my parents and my sister.",
    "coffee with old friends": "I am having coffee with two old friends I have known for years.",
    "talk at work":            "Giving a talk at work, my heart starts racing.",
    "laboratory task":         "Choose one of two shapes on the screen to win points.",
}
FIG4A = ["office party", "team dinner", "neighborhood BBQ", "seminar Q&A", "family lunch", "coffee with old friends"]


# ------------------------------------------------------------------ 1  features from similarities
def features(cos, floor=FLOOR):
    """Normalized similarities: each topic's share of the situation's total similarity to the topics (rows sum to 1)."""
    s = np.maximum(np.asarray(cos, float), floor)
    return s / s.sum(-1, keepdims=True)


# ------------------------------------------------------------------ 2  the generative model of a schema's instances
def log_dirichlet(x, alpha):
    alpha = np.asarray(alpha, float)
    return gammaln(alpha.sum()) - gammaln(alpha).sum() + ((alpha - 1.0) * np.log(x)).sum(-1)


def posterior(x, profiles, theta, prior):
    """Eq. 4: p(c | x) over a deck of schemas.  profiles, theta, prior: dicts keyed by schema (theta may be one number)."""
    names = list(profiles)
    th = {c: (theta[c] if isinstance(theta, dict) else theta) for c in names}
    lj = np.stack([log_dirichlet(x, th[c] * np.asarray(profiles[c])) + np.log(prior[c]) for c in names], -1)
    p = np.exp(lj - lj.max(-1, keepdims=True))
    return dict(zip(names, np.moveaxis(p / p.sum(-1, keepdims=True), -1, 0)))


def similarity(x, theta, xbar_c, xbar_0, theta0=THETA0, prior0=PRIOR0):
    """Eq. 4 with one schema besides the default: the posterior probability that a situation with features x is an
    instance of the schema (profile xbar_c, sharpness theta) and not only the task as described (xbar_0, theta0, prior0)."""
    lo = np.log((1 - prior0) / prior0) + log_dirichlet(x, theta * np.asarray(xbar_c)) - log_dirichlet(x, theta0 * np.asarray(xbar_0))
    return 1.0 / (1.0 + np.exp(-lo))


def path(lam, xbar_c, xbar_0):
    """Features of a constructed scenario a fraction lam of the way from the schema's profile to that of neutral content."""
    return (1.0 - lam) * np.asarray(xbar_c) + lam * np.asarray(xbar_0)


def ml_sharpness(X, xbar):
    """Maximum-likelihood sharpness of a Dirichlet with the given profile, from the features of a schema's instances."""
    r = minimize_scalar(lambda ln: -log_dirichlet(X, np.exp(ln) * xbar).sum(), bounds=(0.0, 9.0), method="bounded")
    return float(np.exp(r.x))


# ------------------------------------------------------------------ reading the saved features (no embedding model needed)
def load(model=0):
    """Everything derived from one embedding model (0: primary; 1: robustness), as NumPy arrays."""
    d = json.load(open(JSON))["models"][MODELS[model] if isinstance(model, int) else model]
    out = {"topics": list(TOPICS), "profiles": {c: np.array(v) for c, v in d["profiles"].items()},
           "x": {k: np.array(v) for k, v in d["x_situations"].items()}, "x_exemplars": {c: np.array(v) for c, v in d["x_exemplars"].items()},
           "cos": {k: np.array(v) for k, v in d["cos_situations"].items()}, "ml_sharpness": d["ml_sharpness"]}
    out["xbar_c"], out["xbar_0"] = out["profiles"]["social evaluation"], out["profiles"][DEFAULT]
    return out


def sim_path(lam, theta, model=0):
    """Similarity of a constructed scenario at fraction lam of the path, for the social-evaluation schema of the simulations."""
    f = load(model); return similarity(path(lam, f["xbar_c"], f["xbar_0"]), theta, f["xbar_c"], f["xbar_0"])


# ------------------------------------------------------------------ embedding the texts (run once)
def embed_all():
    import os, warnings
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false"); warnings.filterwarnings("ignore")
    from sentence_transformers import SentenceTransformer
    import sentence_transformers
    res = {"floor": FLOOR, "theta0": THETA0, "prior0": PRIOR0, "theta_deck": THETA_DECK, "theta_narrow": THETA_NARROW, "theta_broad": THETA_BROAD,
           "topics": TOPICS, "exemplars": EXEMPLARS, "situations": SITUATIONS, "prior": PRIOR,
           "software": {"sentence_transformers": sentence_transformers.__version__}, "models": {}}
    for name in MODELS:
        m = SentenceTransformer(name); enc = lambda texts: m.encode(list(texts), normalize_embeddings=True)   # unit vectors: dot product = cosine
        T = enc(TOPICS.values())
        cos_ex = {c: enc(t) @ T.T for c, t in EXEMPLARS.items()}; cos_new = enc(SITUATIONS.values()) @ T.T
        x_ex = {c: features(v) for c, v in cos_ex.items()}; x_new = features(cos_new)
        prof = {c: v.mean(0) for c, v in x_ex.items()}
        deck = posterior(x_new, prof, THETA_DECK, PRIOR)
        two = {str(int(th)): similarity(x_new, th, prof["social evaluation"], prof[DEFAULT]) for th in (THETA_NARROW, 200.0, 100.0, THETA_BROAD)}
        res["models"][name] = {
            "dim": int(T.shape[1]),
            "cos_exemplars": {c: v.tolist() for c, v in cos_ex.items()}, "cos_situations": dict(zip(SITUATIONS, cos_new.tolist())),
            "x_exemplars": {c: v.tolist() for c, v in x_ex.items()}, "x_situations": dict(zip(SITUATIONS, x_new.tolist())),
            "profiles": {c: v.tolist() for c, v in prof.items()}, "ml_sharpness": {c: ml_sharpness(x_ex[c], prof[c]) for c in x_ex},
            "posterior_deck": {k: {c: float(deck[c][i]) for c in prof} for i, k in enumerate(SITUATIONS)},
            "similarity_two": {th: dict(zip(SITUATIONS, v.tolist())) for th, v in two.items()},
        }
    json.dump(res, open(JSON, "w"), indent=1)
    return res


if __name__ == "__main__":
    res = embed_all(); np.set_printoptions(precision=2, suppress=True)
    for name, d in res["models"].items():
        print(f"\n===== {name} ({d['dim']} dimensions)")
        for c, v in d["profiles"].items(): print(f"  profile {c:24s}", np.array(v), f" ML sharpness {d['ml_sharpness'][c]:.0f}")
        for k in SITUATIONS:
            print(f"  {k:24s} cos", np.array(d["cos_situations"][k]), " x", np.array(d["x_situations"][k]),
                  " deck:", " ".join(f"{v:.2f}" for v in d["posterior_deck"][k].values()),
                  " | sim narrow/broad: %.2f %.2f" % (d["similarity_two"][str(int(THETA_NARROW))][k], d["similarity_two"][str(int(THETA_BROAD))][k]))
    print("wrote", JSON)
