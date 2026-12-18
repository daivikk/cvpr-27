"""The rationale features of Figure 3b: what an agent's stated reasoning refers to.

Each feature is a fixed regular expression or count over the rationale text. Nothing else about
the run is visible to the coder.
"""
from __future__ import annotations

import re

LEXICAL = {
    "CURVE_SHAPE": (  # describes the shape of a curve
        r"\b(curves?|profiles?|shapes?|plots?|plotted|traces?|bands?|envelopes?|"
        r"peaks?|peaking|spikes?|spiky|bumps?|humps?|dips?|troughs?|"
        r"smooth(?:ly|ness)?|jagged|flat(?:ten(?:s|ed|ing)?|ness)?|steep(?:ly|er)?|"
        r"shoulder|tail(?:s)? of|visual (?:shape|form|pattern))\b"
    ),
    "VISUAL_MARKER": (  # refers to seeing the plot
        r"\b(visual(?:ly)?|visib(?:le|ly)|appears?|appearance|looks?|seen in|shown in|displayed|"
        r"the (?:plot|plots|image|figure|panel|panels)|qualitativ(?:e|ely)|by eye|"
        r"no (?:visible|visual)|not (?:visibly|visually))\b"
    ),
    "EXP_INDEX_REF": (  # refers to an earlier experiment by its number
        r"(\bexperiments?\s+\d+\b|\bexp\.?\s*\d+\b|\btrial\s+\d+\b|\brun\s+\d+\b|"
        r"\bthe (?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|initial|latest|last|most recent) "
        r"(?:run|experiment|trial|configuration|candidate|result))"
    ),
    "ONE_FACTOR": (  # compares settings that differ in one factor
        r"\b(hold(?:ing|s)? .{0,60}? (?:fixed|constant|unchanged)|"
        r"keep(?:ing|s)? (?:all |every )?.{0,60}?(?:fixed|constant|unchanged|identical)|"
        r"isolat\w+|"
        r"(?:every|all) other (?:field|setting|choice|parameter|factor)s? (?:fixed|unchanged|identical|constant)|"
        r"controlled (?:comparison|test|change|contrast)|clean (?:comparison|attribution|test)|"
        r"single (?:change|factor|modification)|one (?:factor|change) at a time|"
        r"only (?:change|changing|difference|modif\w+)|sole (?:change|difference)|"
        r"matched (?:comparison|pair|run|contrast)|direct comparison|"
        r"ablat\w+|all else (?:equal|fixed)|otherwise identical|near-?controlled|"
        r"only (?:by )?(?:chang\w+|reduc\w+|lower\w+|rais\w+|increas\w+|remov\w+|modif\w+|adjust\w+|swap\w+)|"
        r"chang\w+ only|reduc\w+ only|the same (?:model|context|settings?|recipe|structure|transform|preprocessing|configuration|two-week|\d+-hour|\d+-step)|"
        r"with(?:out)? changing (?:any|the|other)|preserv\w+ every setting|"
        r"every (?:other )?field (?:identical|fixed|unchanged)|stayed fixed|"
        r"(?:focused|targeted|paired|interpretable|clean|one-variable|one-factor) (?:comparison|test|contrast|ablation|follow-up|attribution|model comparison)|"
        r"while (?:retaining|preserving|keeping) \w+ (?:fixed|constant|unchanged))"
    ),
    "EXPLOIT": (  # refines around the current best
        r"\b(refin\w+|fine-?tun\w+|exploit\w*|"
        r"(?:stay|staying|remain|remaining|keep|keeping|retain\w*|preserv\w*|hold\w*) "
        r"(?:with |near |at |the )?(?:the )?(?:current |winning |best|strongest|leading|successful|incumbent)|"
        r"(?:current|best|winning|strongest|leading|successful|incumbent) "
        r"(?:recipe|configuration|settings?|candidate|region|combination)|"
        r"small(?:er)? (?:adjustment|change|step|perturbation)|around the (?:best|optimum|peak)|"
        r"local (?:refinement|search|comparison)|"
        r"retain(?:s|ing|ed)? (?:the |its |that |those )?(?:best|strongest|successful|winning|proven|favou?red|leading|current|promising|core|same|stronger)|"
        r"preserv(?:e|es|ing|ed) (?:the |its |that |every )?(?:best|strongest|successful|winning|proven|favou?red|leading|current|promising|same|setting)|"
        r"keeps? the (?:successful|proven|winning|best|strongest|current|same|incumbent)|"
        r"anchored to|anchor\b|stay(?:ing)? with|remain(?:ing)? (?:in|with) (?:the|that)|"
        r"(?:same|that) .{0,25}(?:neighbou?rhood|region|family|regime)|closest (?:remaining|untested|available)|"
        r"near-?neighbou?r|empirically (?:best|favou?red)|now-?best|this stronger anchor)\b"
    ),
    "EXPLORE": (  # moves to an untested region or family
        r"\b(untested|unexplored|not (?:yet )?(?:been )?(?:tested|tried|explored|evaluated|visited)|"
        r"explor(?:e|es|ing|ation) (?:the |a |an |other |new |different |broader |untested |remaining )?(?:region|space|regions|alternatives?|transformations?|options?|famil\w+|model)|"
        r"family-level explorat\w+|different (?:region|family|regime|model class|part of|area)|"
        r"new (?:region|regime|family|direction)|diversif\w+|branch(?:ing)? out|"
        r"alternative (?:family|algorithm|model|approach|regime|model class)|"
        r"credible alternative|switch(?:ing)? to|model class|model famil\w+|"
        r"replacing \w+ with|try a (?:different|new))\b"
    ),
}

PANELS = {  # the evidence channels a rationale can name
    "val_acc":      r"\b(validation accurac\w+|val(?:idation)?[ -]acc\w*|accurac\w+)\b",
    "train_loss":   r"\b(train(?:ing)?[ -]loss)\b",
    "val_loss":     r"\b(val(?:idation)?[ -]loss)\b",
    "observed":     r"\b(observed (?:series|values|curve)|actuals?)\b",
    "predicted":    r"\b(predicted (?:series|values|curve)|prediction curve)\b",
    "abs_error":    r"\b(absolute[ -]error|abs\.? error|mase|error (?:curve|profile|peak))\b",
    "signed_error": r"\b(signed[ -]error|bias|under-?predict\w+|over-?predict\w+)\b",
    "ep_return":    r"\b(episode[ -]return|returns?\b|reward curve)\b",
    "entropy":      r"\b(entropy)\b",
    "value_err":    r"\b(value[ -](?:error|fit|loss)|normali[sz]ed value|nve|td[ -]error|critic)\b",
    "epsilon":      r"\b(epsilon|exploration schedule)\b",
}

HEDGE_NUM = (r"(?:about|around|roughly|approximately|approx\.?|near(?:ly)?|~|circa|"
             r"close to|on the order of|just (?:above|below|under|over)|"
             r"in the (?:region|vicinity) of)")
NUM_RE = re.compile(r"(?<![A-Za-z0-9_.\-])(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")
HEDGED_NUM_RE = re.compile(HEDGE_NUM + r"\s*(?:of\s+)?(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", re.I)

# A quantity an experiment produced.
OUTCOME_TERM = re.compile(
    r"\b(accurac\w+|\bacc\b|mase|error|return|performance|score[ds]?|scoring|loss|entropy|"
    r"result|reach\w+|achiev\w+|finish\w+|attain\w+|%)", re.I)

# A number next to a hyperparameter name is a proposed value, not an observed result.
HP_NAME = (r"(?:lr|learning[ _-]?rate|weight[ _-]?decay|drop[ _-]?path|colou?r[ _-]?jitter|"
           r"randaugment|rand-m\w*|random[ _-]?erasing|erasing|"
           r"context|rolling|transform|normali[sz]\w*|diff\d*|"
           r"algorithm|clip(?:[ _-]?coef)?|clipping|ent(?:ropy)?[ _-]?(?:coef\w*|regulari\w*)|"
           r"gae[ _-]?lambda|lambda|gamma|discount|max[ _-]?grad[ _-]?norm|gradient[ _-]?norm|"
           r"replay[ _-]?(?:ratio|capacity)|replay|rollout[ _-]?horizon|horizon|"
           r"update[ _-]?epochs|epochs?|vf[ _-]?coef|value[ _-]?(?:coef\w*|weight\w*)|"
           r"batch[ _-]?size|eps[ _-]?decay|target[ _-]?period|utd|learning[ _-]?starts|"
           r"severity|probability|prob|seeds?|m\d)")
HP_BEFORE_RE = re.compile(r"\b" + HP_NAME + r"(?:(?!\.\s)[^;]){0,40}?$", re.I)
UNIT_AFTER_RE = re.compile(r"^\s*(?:%|)\s*[-]?\s*(?:hours?|hrs?|epochs?|steps?|bins?|seeds?|"
                           r"experiments?|runs?|trials?|points?|/\s*100)\b", re.I)

# an explicit two-value comparison, e.g. "from 63.40% to 67.88%", "68.15% versus 67.66%"
DELTA_PAIR_RE = re.compile(
    r"(\d+(?:\.\d+)?%?)\s*(?:to|versus|vs\.?|compared (?:to|with)|\u2192|->|,\s*)\s*"
    r"(?:about |around |roughly |approximately |near(?:ly)? )?(\d+(?:\.\d+)?%?)", re.I)
FROM_TO_RE = re.compile(r"\bfrom\s+[^.,;]{0,30}?\d[^.,;]{0,30}?\bto\s+[^.,;]{0,30}?\d", re.I)


def features(rationale: str) -> dict[str, bool]:
    t = (rationale or "").replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
    t = t.replace("\u2019", "'").replace("\u00d7", "x")
    out = {name: bool(re.search(rx, t, re.I)) for name, rx in LEXICAL.items()}
    out["MULTI_PANEL"] = sum(bool(re.search(rx, t, re.I)) for rx in PANELS.values()) >= 2
    hedged = {m.start(1) for m in HEDGED_NUM_RE.finditer(t)}
    observed = []
    for m in NUM_RE.finditer(t):
        start, end = m.start(1), m.end(1)
        proposed = bool(HP_BEFORE_RE.search(t[max(0, start - 70):start])) or bool(UNIT_AFTER_RE.match(t[end:end + 16]))
        if not proposed and OUTCOME_TERM.search(t[max(0, start - 120):min(len(t), start + 60)]):
            observed.append((m.group(1), start in hedged))
    out["EXACT_NUM"] = any(_sigfigs(v) >= 4 and not h for v, h in observed)
    out["APPROX_NUM"] = any(h for _, h in observed)
    out["DELTA_PAIR"] = bool(DELTA_PAIR_RE.search(t) or FROM_TO_RE.search(t))
    return out


def _sigfigs(token: str) -> int:
    digits = token.lstrip("-+").split("e")[0].split("E")[0]
    d = digits.replace(".", "").lstrip("0")
    return len(d.rstrip("0")) if "." not in digits else len(d)
