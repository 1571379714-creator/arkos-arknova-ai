"""Sponsor effects for the opt-in promotional card packs."""
from . import cards, effects as E, marine, marine_sponsors
from .state import note


def person_sponsor(state, card_id):
    if card_id == "282":
        return True
    if state.ruleset == "marine":
        return card_id in marine_sponsors.PERSON_SPONSORS
    facts = cards.opening_card(state, card_id)
    return facts["type"] == "sponsor" and facts.get("human", False)


def on_sponsor_played(state, p, card_id):
    if "dice-tower-2024" not in state.promo_packs or not person_sponsor(state, card_id):
        return
    if card_id == "282":
        revealed, found = marine.search_deck(state, p, lambda cid: person_sponsor(state, cid),
                                            recycle=True, description="Promotion Team person sponsor")
        note(state, p, "promotion_team_reveal", (revealed, found))
    for step in range(state.n):
        owner = (p + step) % state.n
        if "282" in state.players[owner].zoo_cards:
            E.gain(state, owner, "money", 2)
            E.gain(state, owner, "appeal", 1)


def arcade_income(state, p):
    E.gain(state, p, "money", state.players[p].appeal // 10)


def score_endgame(state):
    if not state.promo_packs:
        return
    appeal = [player.appeal for player in state.players]
    for p, player in enumerate(state.players):
        if "281" in player.zoo_cards:
            E.score(state, p, "appeal", min(4, 2 * sum(other < appeal[p] for other in appeal)))
        if "282" in player.zoo_cards:
            count = sum(person_sponsor(state, cid) for cid in player.zoo_cards)
            E.score(state, p, "conservation", 1 if count >= 5 else 0)


E.INCOME["281"] = arcade_income
