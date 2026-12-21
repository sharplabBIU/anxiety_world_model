"""Round 26 (Paul, 29 Nov 2026): a task schema is an ABSTRACT TASK that holds its own transitions and rewards, and this
file applies it to a task by matching states (Supplementary S4; Figure 1 of the main text).

A schema holds, set by hand:

  abstract states and actions   a starting state, abstract actions and abstract outcomes, each a category of concrete
                                ones with a meaning of its own (a short text)
  causal knowledge (P)          attached to TRANSITIONS: the probability of each abstract outcome z' after each abstract
                                action from the starting state, P_c(z' | z, a)
  intrinsic goals (R)           attached to STATES: the reward R_c(z') of arriving at each abstract outcome, in a currency
                                common to all tasks
  action avoidance (pi)         the pruning threshold tau

Applying a schema to a task is a matching of states.
  R  a concrete outcome takes the reward of the abstract outcome it matches (one state is matched).
  P  a concrete transition (state, action, next state) takes the probability of the abstract transition it matches (the
     start state, the action and the end state are each matched).
In general a match is a matter of degree (the share of a concrete element's similarity in meaning that falls on each
abstract element; rr_state_binding.py), and rewards and probabilities are the corresponding weighted averages.  In the
simulations each element of the party task matches exactly one abstract element (PARTY["binding"], set by hand), so
rewards and probabilities are read straight off the schema.  A component a schema does not hold, and an element that
matches nothing, is taken from the task as instructed.

Rounds 22 to 25 translated the task's own rewards and probabilities through a value function and two probability curves.
Paul replaced that with the direct attachment above; the agents' tables are unchanged (check()).
"""
import sys, pathlib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

# ------------------------------------------------------------------ the schemas: abstract states and actions, transitions between them, rewards on them
SCHEMAS = {
    "normative": dict(start=None, outcomes={}, actions={}, P=None, tau={"": 4.0}),                       # the task as instructed
    "achievement-sensitive": dict(
        start="I am doing something at which I can succeed or fail.",
        outcomes={"success":       dict(text="I do something impressive and it is recognized.", R=3.0),
                  "falling short": dict(text="I am unremarkable, or I fail.", R=-3.0)},
        actions={}, P=None,                                                                             # holds no causal knowledge of its own
        tau={"": 4.0}),
    "socially undesirable": dict(
        start="Other people are watching me and can judge or evaluate me.",
        outcomes={"ridicule":        dict(text="People laugh at me and make fun of me.", R=-3.0),
                  "nothing happens": dict(text="Nothing much happens; people respond politely and move on.", R=0.0),
                  "rejection":       dict(text="People reject me, turn away from me, or put me down.", R=-6.0)},
        actions={"exposing myself fully":    "I put myself at the center of attention.",
                 "exposing myself partly":   "I join in and take part with the others.",
                 "exposing myself a little": "I stay on safe, neutral ground with the others.",
                 "protecting myself":        "I hold back, stay quiet, or leave, to protect myself."},
        # P_c(outcome | starting state, action), over (ridicule, nothing happens, rejection)
        P={"exposing myself fully":    (0.35, 0.35, 0.30),
           "exposing myself partly":   (0.35, 0.40, 0.25),
           "exposing myself a little": (0.30, 0.55, 0.15),
           "protecting myself":        (0.01, 0.97, 0.02)},
        tau={"simulator": 4.0, "pruner": 2.0}),
}

# ------------------------------------------------------------------ the party task as instructed, described in words, and the matching set by hand
PARTY = dict(
    start="I am at a party among people I know a little.",
    actions={"impress": "I try to impress the group.", "banter": "I banter with the group.", "smalltalk": "I make small talk.", "withdraw": "I withdraw from the group."},
    outcomes={"laughter": "The group laughs.", "nod": "Someone gives me a polite nod.", "rebuff": "Someone rebuffs me."},
    P0={"impress": (0.45, 0.40, 0.15), "banter": (0.50, 0.40, 0.10), "smalltalk": (0.25, 0.70, 0.05), "withdraw": (0.05, 0.85, 0.10)},
    R0={"laughter": 3.0, "nod": 0.0, "rebuff": -3.0},
    binding={
        "normative": dict(outcomes={}, actions={}),
        "achievement-sensitive": dict(outcomes={"laughter": "success", "nod": "falling short", "rebuff": "falling short"}, actions={}),
        "socially undesirable": dict(outcomes={"laughter": "ridicule", "nod": "nothing happens", "rebuff": "rejection"},
                                     actions={"impress": "exposing myself fully", "banter": "exposing myself partly", "smalltalk": "exposing myself a little",
                                              "withdraw": "protecting myself"}),
    },
)


def apply(schema, task=PARTY, binding=None):
    """The schema's content for a task, by matching: (P[action] over the task's outcomes, R[outcome])."""
    S = SCHEMAS[schema]; b = binding or task["binding"][schema]; outs = list(task["outcomes"]); zs = list(S["outcomes"])
    # R: each outcome takes the reward of the abstract outcome it matches
    R = {o: (S["outcomes"][b["outcomes"][o]]["R"] if o in b["outcomes"] else float(task["R0"][o])) for o in outs}
    P = {}
    for a in task["actions"]:                            # P: each transition takes the probability of the abstract transition it matches
        p0 = np.array(task["P0"][a], float); za = b["actions"].get(a)
        if S["P"] is None or za is None: P[a] = p0; continue
        pz = dict(zip(zs, S["P"][za])); p = np.zeros(len(outs)); matched = np.array([o in b["outcomes"] for o in outs])
        for z in zs:                                     # outcomes that match the same abstract outcome share its probability as instructed
            idx = [i for i, o in enumerate(outs) if b["outcomes"].get(o) == z]
            if idx: p[idx] = pz[z] * p0[idx] / p0[idx].sum()
        if (~matched).any(): p[~matched] = (1 - p.sum()) * p0[~matched] / p0[~matched].sum()   # outcomes that match nothing take what remains
        P[a] = p / p.sum()
    return P, R


def check():
    """The content applied to the party task equals the tables of the simulations, entry for entry."""
    import world_model_sim as wm
    assert list(PARTY["P0"]) == wm.ACTIONS and all(np.allclose(PARTY["P0"][a], wm.P_DEFAULT[a]) for a in wm.ACTIONS) and PARTY["R0"] == wm.R_DEFAULT
    pairs = {"healthy": ("normative", ""), "achievement": ("achievement-sensitive", ""),
             "social_sim": ("socially undesirable", "simulator"), "social_prune": ("socially undesirable", "pruner")}
    for agent, (schema, variant) in pairs.items():
        P, R = apply(schema); A = wm.AGENTS[agent]
        for a in wm.ACTIONS: assert np.allclose(P[a], A["P"][a]), (agent, a, P[a], A["P"][a])
        assert all(abs(R[o] - A["R"][o]) < 1e-12 for o in R), (agent, R, A["R"])
        assert SCHEMAS[schema]["tau"][variant] == A["tau"], (agent, "tau")
    for s in SCHEMAS.values():
        if s["P"] is not None: assert all(abs(sum(p) - 1) < 1e-12 for p in s["P"].values())
    return True


if __name__ == "__main__":
    print("applied content equals the simulation tables for all four agents:", check())
    for s in SCHEMAS:
        P, R = apply(s); print(f"\n{s}: R = {R}")
        for a, p in P.items(): print(f"   {a:10s} {np.round(p, 2)}")
