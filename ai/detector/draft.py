"""Drafts a case note from measured facts. No LLM, no invented evidence.

Every sentence of the note comes from a fact computed on the transactions, and
carries its id (F1, F2...). What the platform does not know is listed as such.
"""
from __future__ import annotations

import math

from detector.model import percent
from detector.rules import RULES
from detector.schemas import DraftResponse, Fact, ScoreRequest, ScoreResponse

NAMES_FR = {"structuring": "fractionnement", "smurfing": "smurfing", "layering": "empilage",
            "other": "autre schéma"}
RULES_FR = {
    "THRESHOLD_AVOIDANCE": "3 paiements ou plus entre 90 % et 100 % du seuil déclaratif de 10 000 en 30 jours",
    "FAN_IN": "Fonds reçus de 10 comptes différents ou plus en 7 jours",
    "PASS_THROUGH": "Entre 80 % et 105 % des fonds reçus en 72 heures (au moins 5 000 GBP) sont renvoyés",
}
assert RULES_FR.keys() == RULES.keys()


def build(req: ScoreRequest, s: ScoreResponse, f: dict) -> DraftResponse:
    tx = req.transaction
    facts: list[Fact] = []
    indicators: list[str] = []

    def add(en: str, fr: str, indicator: str | None = None) -> None:
        facts.append(Fact(id=f"F{len(facts) + 1}", en=en, fr=fr))
        if indicator:
            indicators.append(indicator)

    n = lambda k: 0 if math.isnan(f[k]) else int(f[k])
    has = lambda k: not math.isnan(f[k])
    when = tx.timestamp.strftime("%Y-%m-%d %H:%M")
    add(f"On {when}, account {tx.sender_account} sent {tx.amount:,.2f} {tx.currency} to account {tx.receiver_account}.",
        f"Le {when}, le compte {tx.sender_account} a envoyé {tx.amount:,.2f} {tx.currency} au compte {tx.receiver_account}.")
    if n("pair_count") == 0:
        add("No earlier payment between these two accounts was found in the last 90 days.",
            "Aucun paiement antérieur entre ces deux comptes sur les 90 derniers jours.", "NEW_RELATIONSHIP")
    else:
        add(f"{n('pair_count')} earlier payment(s) between these two accounts in the last 90 days.",
            f"{n('pair_count')} paiement(s) antérieur(s) entre ces deux comptes sur les 90 derniers jours.")
    if n("sender_out_count"):
        add(f"The sender made {n('sender_out_count')} payment(s) to {n('sender_out_counterparties')} account(s) in the last 90 days.",
            f"L'émetteur a effectué {n('sender_out_count')} paiement(s) vers {n('sender_out_counterparties')} compte(s) sur les 90 derniers jours.",
            "MANY_BENEFICIARIES" if n("sender_out_counterparties") >= 10 else None)
    if n("receiver_in_count"):
        add(f"The receiver got {n('receiver_in_count')} payment(s) from {n('receiver_in_counterparties')} account(s) in the last 90 days.",
            f"Le bénéficiaire a reçu {n('receiver_in_count')} paiement(s) de {n('receiver_in_counterparties')} compte(s) sur les 90 derniers jours.",
            "MANY_SENDERS" if n("receiver_in_counterparties") >= 10 else None)
    if has("amount_vs_sender_mean") and f["amount_vs_sender_mean"] >= 5:
        r = f["amount_vs_sender_mean"]
        add(f"The amount is {r:.1f} times the sender's average payment.",
            f"Le montant représente {r:.1f} fois le paiement moyen de l'émetteur.", "UNUSUAL_AMOUNT")
    if has("sender_in_gap_h") and f["sender_in_gap_h"] <= 72 and 0.7 <= f["amount_vs_last_received"] <= 1.1:
        h, p = f["sender_in_gap_h"], f["amount_vs_last_received"]
        add(f"The sender received money {h:.0f} h earlier; this payment equals {p:.0%} of that amount.",
            f"L'émetteur a reçu des fonds {h:.0f} h plus tôt ; ce paiement équivaut à {p:.0%} de ce montant.", "RAPID_PASS_THROUGH")
    if f["cross_border"] == 1:
        add(f"The payment crosses a border ({tx.sender_country} to {tx.receiver_country}).",
            f"Le paiement est transfrontalier ({tx.sender_country} vers {tx.receiver_country}).", "CROSS_BORDER")
    if f["currency_change"] == 1:
        add(f"The currency changes from {tx.currency} to {tx.received_currency}.",
            f"La devise passe de {tx.currency} à {tx.received_currency}.", "CURRENCY_CHANGE")
    for rule in s.rule_hits:
        add(f"Rule {rule}: {RULES[rule][0].lower() + RULES[rule][1:]}.", f"Règle {rule} : {RULES_FR[rule][0].lower() + RULES_FR[rule][1:]}.", rule)
    kind = max(s.typologies, key=s.typologies.get)
    add(f"The detector (v{s.model_version}) gives a risk of {percent(s.risk_score)} (alert threshold {s.threshold:.1%}); closest pattern: {kind}.",
        f"Le détecteur (v{s.model_version}) donne un risque de {percent(s.risk_score)} (seuil d'alerte {s.threshold:.1%}) ; schéma le plus proche : {NAMES_FR[kind]}.")

    lines = lambda lang: "\n".join(f"- {getattr(x, lang)} [{x.id}]" for x in facts)
    en = (f"DRAFT CASE NOTE - NOT A FILED REPORT\n\nObserved facts\n{lines('en')}\n\n"
          "Not available to this platform\n- Customer identity checks (KYC), occupation, beneficial owners\n"
          "- Purpose of the payment, devices or IP addresses, sanctions screening\n\n"
          "Next step\nAn analyst must review the case. A model score is not proof of laundering.")
    fr = (f"BROUILLON DE NOTE DE CAS - PAS UNE DÉCLARATION DÉPOSÉE\n\nFaits observés\n{lines('fr')}\n\n"
          "Informations absentes de la plateforme\n- Connaissance client (KYC), profession, bénéficiaires effectifs\n"
          "- Motif du paiement, appareils ou adresses IP, filtrage des sanctions\n\n"
          "Étape suivante\nUn analyste doit examiner le dossier. Un score de modèle n'est pas une preuve de blanchiment.")
    return DraftResponse(transaction_id=tx.id, risk_score=s.risk_score, recommendation="HUMAN_REVIEW",
                         indicators=indicators, facts=facts, draft_en=en, draft_fr=fr,
                         generator="facts-template-1")
