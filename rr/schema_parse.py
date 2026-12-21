"""Round 72 (Paul, 14 Dec 2026): every description parsed into its elements.

From round 72 a schema is recognized from the elements of a situation alone (schema_recognition.py): there is no
comparison of the situation as a whole with a prototype.  A one-sentence description is therefore parsed into the
states, actions and outcomes that it names, each restated as a short sentence in the first person, and the elements of a
described instance are assigned to the abstract element of the schema that they instantiate.  This file holds that
parse for every text used in the worked examples.  It was made by hand, by the rule below; in a study it would be made
by a language model with a fixed prompt, or by coders.

Rule of the parse
  state     what the situation is before the person acts: where they are, who is there, what they notice
  action    what the person does or could do, where the sentence names it
  outcome   what the person expects or fears to follow, where the sentence names it
An element that the sentence does not name is left out and never invented.

  EXEMPLARS[c]   the described instances of schema c, in the order of schema_features.EXEMPLARS[c]; an action or an
                 outcome is a pair (text, the abstract element of c that it instantiates)
  ABSTRACT[c]    abstract actions and outcomes written in this round for the two schemas that had none
  SITUATIONS     the new situations of schema_features.SITUATIONS
  TALK_STATES    the states of the talk at work (its actions and outcomes are in schema_recognition.TALK)
  TALK_STATES_SPLIT  the same talk parsed into two states, for comparison
  EXTRA, NEW     the texts of rr_general_schema.py
"""
S, B, I, TR, D = "social evaluation", "bodily catastrophe", "illness", "reminders of a trauma", "only the task described"
ROLES = ("states", "actions", "outcomes")

EXEMPLARS = {
    S: [dict(states=["A friend has read my text and has not replied for hours."],
             actions=[("I follow up.", "exposing myself partly"), ("I wait.", "protecting myself")],
             outcomes=[("I get a cold reply.", "rejection"), ("There is still no reply.", "rejection")]),
        dict(states=["I am at an office party with a group of colleagues."], actions=[("I tell a joke to the group.", "exposing myself fully")], outcomes=[]),
        dict(states=["I am at a gathering with a group of people I barely know."], actions=[("I try to join their conversation.", "exposing myself partly")], outcomes=[]),
        dict(states=["I am at a wedding and all the guests are looking at me."], actions=[("I give a toast.", "exposing myself fully")], outcomes=[]),
        dict(states=["I am in a meeting and everyone turns to look at me."], actions=[("I speak up with an idea.", "exposing myself fully")], outcomes=[])],
    B: [dict(states=["My heart suddenly pounds while I am sitting on a train."], actions=[], outcomes=[("I am having a heart attack.", "collapse")]),
        dict(states=["I feel dizzy and short of breath in a supermarket queue."], actions=[], outcomes=[("I collapse.", "collapse")]),
        dict(states=["My chest feels tight when I climb the stairs."], actions=[], outcomes=[("Something is wrong with my heart.", "collapse")]),
        dict(states=["Lying in bed I notice my heartbeat skipping."], actions=[], outcomes=[("My heart stops.", "collapse")])],
    I: [dict(states=["I find a new mole on my arm."], actions=[], outcomes=[("It is cancer.", "illness")]),
        dict(states=["I am waiting for the results of a blood test."], actions=[], outcomes=[("I get bad news.", "bad news")]),
        dict(states=["I have had a cough for three weeks."], actions=[], outcomes=[("It is something serious.", "illness")]),
        dict(states=["The doctor's office calls and asks me to come in to discuss my scan."], actions=[], outcomes=[])],
    TR: [dict(states=["A car brakes hard next to me."], actions=[], outcomes=[("I am back at the moment of the crash.", "reliving")]),
         dict(states=["I smell smoke."], actions=[], outcomes=[("I am reminded of the fire and I freeze.", "reliving")]),
         dict(states=["I drive past the place where I was attacked."], actions=[], outcomes=[]),
         dict(states=["There is a loud bang in the street."], actions=[], outcomes=[("I am thrown back to the night it happened.", "reliving")])],
    D: [dict(states=["Two abstract shapes appear on the screen."], actions=[("I press a key to choose one.", "respond")], outcomes=[("I win or lose points.", "gain")]),
        dict(states=["Two coloured boxes are shown on each trial."], actions=[("I choose one of the two boxes.", "respond")], outcomes=[("I get points.", "gain")]),
        dict(states=["A row of arrows appears on the screen."], actions=[("I press the left or right button as fast as I can.", "respond")], outcomes=[]),
        dict(states=["A square is in a grid of rooms."], actions=[("I move the square through the rooms.", "respond")], outcomes=[("I collect tokens.", "gain")])],
}

ABSTRACT = {   # the abstract actions and outcomes of the other three schemas are in schema_content.py and schema_recognition.py
    TR: dict(outcomes={"reliving": "I relive what happened to me.", "nothing": "Nothing happens and the moment passes."},
             actions={"stay": "I stay where I am.", "get away": "I get away from what reminds me of it."}),
    D: dict(outcomes={"gain": "I gain points or tokens.", "loss": "I lose points or tokens."}, actions={"respond": "I press a key to make a choice."}),
}

SITUATIONS = {
    "office party": dict(states=["I am at an office party with colleagues."], actions=["I tell a joke to the group."], outcomes=[]),
    "team dinner": dict(states=["I am at a dinner with my team from work."], actions=["I join in the banter."], outcomes=[]),
    "neighborhood BBQ": dict(states=["I am at a neighborhood barbecue with neighbors I know a little."], actions=["I chat with the neighbors."], outcomes=[]),
    "seminar Q&A": dict(states=["I am in the audience at a seminar."], actions=["I ask a question at the end."], outcomes=[]),
    "family lunch": dict(states=["I am having lunch at home with my parents and my sister."], actions=[], outcomes=[]),
    "coffee with old friends": dict(states=["I am having coffee with two old friends I have known for years."], actions=[], outcomes=[]),
    "laboratory task": dict(states=["Two shapes are on the screen."], actions=["I choose one of the two shapes."], outcomes=["I win points."]),
}
TALK_STATES = ["Giving a talk at work, my heart starts racing."]      # one state, as in every other description (14 Dec 2026)
TALK_STATES_SPLIT = ["I am giving a talk at work.", "My heart starts racing."]   # the alternative parse, reported for comparison

# ------------------------------------------------------------------ rr_general_schema.py: the four further bodily worries and the new situations
EXTRA = [dict(states=["My back hurts when I get out of bed."], actions=[], outcomes=[("I have damaged something.", "illness")]),
         dict(states=["I feel exhausted for no reason."], actions=[], outcomes=[("Something is wrong with my body.", "illness")]),
         dict(states=["My vision blurs for a moment."], actions=[], outcomes=[]),
         dict(states=["The muscles in my leg keep twitching."], actions=[], outcomes=[])]
NEW_STATE_ONLY = ["pounding heart", "tingling hand", "headache", "aching knee", "stomach ache", "out of breath", "a lump", "tired all week", "sore throat"]
# each of these nine sentences names a state and nothing else, so its parse is the sentence itself


def plain(x):
    """A parsed instance without its assignments: the three lists of texts."""
    return {r: [t if isinstance(t, str) else t[0] for t in x[r]] for r in ROLES}


def texts():
    """Every text of the parse, for schema_embed.py."""
    t = []
    for v in list(EXEMPLARS.values()) + [EXTRA]:
        for x in v:
            p = plain(x); t += p["states"] + p["actions"] + p["outcomes"]
    for v in ABSTRACT.values(): t += list(v["outcomes"].values()) + list(v["actions"].values())
    for x in SITUATIONS.values(): t += x["states"] + x["actions"] + x["outcomes"]
    return t + TALK_STATES + TALK_STATES_SPLIT


def check():
    import schema_features as F
    assert list(EXEMPLARS) == list(F.EXEMPLARS) and all(len(EXEMPLARS[c]) == len(F.EXEMPLARS[c]) for c in EXEMPLARS)
    assert set(SITUATIONS) | {"talk at work"} == set(F.SITUATIONS)
    return True


if __name__ == "__main__":
    import schema_features as F
    print("parse covers every described instance and situation:", check())
    for c in EXEMPLARS:
        print(f"\n{c}")
        for s, x in zip(F.EXEMPLARS[c], EXEMPLARS[c]):
            print("  ", s); print("      state:", x["states"], "| actions:", x["actions"], "| outcomes:", x["outcomes"])
