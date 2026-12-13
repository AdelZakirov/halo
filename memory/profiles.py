"""Memory episodes about made-up things of every kind, not only people: a model behind an API (memory.hosted) lists
entity types for each domain (`types`), then writes profiles of fictional entities of each type, each with attributes,
interchangeable values and sentence templates (`profiles`); `episodes` builds memory.people records from them. Every
fifth type of a domain belongs to the eval split, so eval asks about kinds of facts training never saw:
    python -m memory.profiles types --out data/datasets/memory_profiles/types.jsonl
    python -m memory.profiles profiles --types data/datasets/memory_profiles/types.jsonl --out .../profiles.jsonl
    python -m memory.profiles episodes --profiles .../profiles.jsonl --split eval --facts 4,8,16,24 --episodes 300 \\
        --out ...
"""

import argparse
import json
import logging
import math
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from memory.hosted import BACKENDS, Client
from memory.people import FILLERS, SPLITS, UNKNOWN, Episode, Note, Question

logger = logging.getLogger(__name__)

DOMAINS = (
    "software projects and code libraries", "servers, networks and cloud infrastructure", "databases and APIs",
    "mathematics problems and competitions", "physics experiments and instruments", "chemistry and materials",
    "biology: genes, proteins, species and lab work", "medicine: drugs, clinical trials and patients",
    "music: bands, albums, songs and tours", "films and TV series", "books, authors and publishing",
    "video games and board games", "sports teams, athletes and tournaments", "company reports and quarterly results",
    "startups, funding rounds and investors", "personal finance: accounts, loans, budgets and bills",
    "stocks, funds and markets (fictional)", "travel: flights, hotels and itineraries", "restaurants and recipes",
    "real estate and home repairs", "cars, bikes and vehicles", "space missions and astronomy",
    "weather, climate and environment", "agriculture, farms and gardens", "schools, courses and exams",
    "university research labs and papers", "conferences, meetings and events", "law: cases, contracts and courts",
    "government, policy and elections", "consumer products and gadgets", "museums, art and exhibitions",
    "history: invented battles, dynasties and archives", "geography: invented towns, rivers and islands",
    "family, friends and personal life", "pets and animals", "health, fitness and sleep",
    "project management: tasks, deadlines and owners", "customer support tickets and orders",
    "shipping, logistics and warehouses", "manufacturing and factories", "energy: power plants and grids",
    "fashion and clothing brands", "online communities, chat groups and social media",
    "hobbies and collections", "religion, mythology and folklore (invented)", "languages and linguistics",
    "theatre, dance and opera", "podcasts, radio and journalism", "security incidents and passwords policies",
    "hardware: chips, GPUs and robots",
)  # fmt: skip
EVAL_EVERY = 5  # every fifth type of a domain goes to eval
ATTRIBUTE_KEYS = ("noun", "values", "states", "changes", "retractions", "questions")
COUNTS = {"values": 6, "states": 4, "changes": 2, "retractions": 2, "questions": 3}
VALUE_FIRST = {"states": 2, "changes": 1}  # templates asked per list that put {value} before {entity}
MAX_VALUE_WORDS = 40

TYPES_ASK = (
    "Domain: {domain}.\n\nList {count} different kinds of things in this domain that someone might keep notes "
    "about and later ask questions about, from everyday to specialised, for example kinds of objects, documents, "
    "people's roles, places, events or records. Each kind is a short noun phrase in the singular. Answer with a JSON "
    'object {{"types": [...]}} and nothing else.'
)
PROFILES_ASK = """Invent {count} fictional entities of this kind: {kind} (domain: {domain}).

For each entity write:
- "names": {names} different made-up names that fit this kind, each unique and distinctive (2 to 5 words; invented \
words are welcome; no real people, companies or products).
- "attributes": exactly {attributes} attributes, the facts someone would write down about such an entity. Mix kinds of \
value: numbers with units, dates, years, versions, codes, amounts of money, names of people or places, colours, \
categories, phrases, descriptions, quotes, rules, steps, formulas, lines of code. Mix lengths too: about half the \
attributes take short values (1 to 3 words), some take medium ones (4 to 12 words, such as an address, a title or a \
short phrase), and at least one takes long ones (13 to {max_words} words: a description, a quoted remark, a rule, an \
instruction, a symptom list or a line of code, as a phrase or sentence without a final full stop). Each attribute \
has:
  - "noun": what the attribute is, a short noun phrase such as "release year" or "lead engineer".
  - "values": {values} interchangeable values of the attribute's length; each fits every template below, none \
contains another, none is "unknown".
  - "states": {states} sentences that state the fact, with the placeholders {{entity}} and {{value}} once each. In \
at least {states_first} of them {{value}} comes before {{entity}}, but never as the sentence's first word \
(e.g. "A budget of {{value}} was approved for {{entity}}.").
  - "changes": {changes} sentences that say the value changed to a new one, with {{entity}} and {{value}} once \
each and optionally {{old}} for the previous value; in at least {changes_first} of them {{value}} comes before \
{{entity}}, never as the first word.
  - "retractions": {retractions} sentences that withdraw the fact so it is no longer known (it was wrong, \
cancelled, removed or undecided), with {{entity}} once and optionally {{old}}, and no {{value}}.
  - "questions": {questions} differently worded questions with {{entity}} once whose answer is the value alone.

Templates must keep the literal placeholders {{entity}}, {{value}} and {{old}}: never write an actual value or name \
into a template; the values go only into "values". Write the {{value}} exactly as it should appear, with no article \
or capital that only some values would need. Names are capitalised like proper names. One attribute, for example:
{{"noun": "release year", "values": ["2017", "2009", "1998", "2021", "2013", "2004"],
"states": ["{{entity}} was released in {{value}}.", "The release year of {{entity}} is {{value}}.",
"Back in {{value}}, {{entity}} came out.", "The year {{value}} saw the release of {{entity}}."],
"changes": ["The release of {{entity}} moved from {{old}} to {{value}}.",
"Only in {{value}}, not {{old}}, did {{entity}} actually come out."],
"retractions": ["Nobody knows anymore when {{entity}} was released.", "The release year {{old}} for {{entity}} was \
an error and has been withdrawn."],
"questions": ["When was {{entity}} released?", "What is the release year of {{entity}}?", "In which year did \
{{entity}} come out?"]}}
Answer with a JSON object {{"profiles": [{{"names": [...], "attributes": [...]}}, ...]}} and nothing else."""
MENTIONS = (
    "{name} came up in a conversation today.",
    "I made a note to look into {name} later.",
    "Someone asked me about {name} this morning.",
    "I bookmarked a page about {name}.",
    "{name} was on the agenda again.",
    "I read a short piece about {name}.",
    "A colleague mentioned {name} over coffee.",
    "I still need to follow up on {name}.",
)
GENERIC_RETRACTIONS = (
    "Please forget what I told you about the {noun} of {entity}.",
    "Never mind what I said about the {noun} of {entity}.",
    "What I said about the {noun} of {entity} was wrong, so drop it.",
    "Scratch what I told you about the {noun} of {entity}.",
)
PLACEHOLDER = re.compile(r"\{(\w+)\}")
FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


@dataclass(frozen=True)
class Attribute:
    noun: str
    values: tuple[str, ...]
    states: tuple[str, ...]
    changes: tuple[str, ...]
    retractions: tuple[str, ...]
    questions: tuple[str, ...]


@dataclass(frozen=True)
class Profile:
    domain: str
    kind: str
    split: str
    names: tuple[str, ...]
    attributes: tuple[Attribute, ...]


def split_of_type(index: int) -> str:
    """The split of a domain's index-th type."""
    return "eval" if index % EVAL_EVERY == EVAL_EVERY - 1 else "train"


def parse_json(reply: str | None) -> dict | None:
    """The JSON object a reply holds, without a code fence around it; None when it holds none."""
    if not reply:
        return None
    try:
        parsed = json.loads(FENCE.sub("", reply.strip()))
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _fields(template: str) -> list[str]:
    return PLACEHOLDER.findall(template)


def _value_first(template: str) -> bool:
    return template.index("{value}") < template.index("{entity}")


def _valid_template(template: str, required: set[str], allowed: set[str]) -> bool:
    """The template holds each required placeholder once and no other; a {value} opens the template or follows a
    space and is followed by no letter or digit, so its tokens are the ones it has after a space in an answer."""
    fields = _fields(template)
    counts = {field: fields.count(field) for field in fields}
    if "{value}" in template:
        before, after = template.split("{value}", 1)
        if (before and not before.endswith(" ")) or (after and after[0].isalnum()):
            return False
    return (
        set(counts) <= allowed
        and required <= set(counts)
        and all(count == 1 for count in counts.values())
        and template.count("{") == len(fields)
        and template.count("}") == len(fields)
    )


def validate_attribute(raw: dict) -> Attribute | None:
    """The attribute, or None when it breaks a rule of PROFILES_ASK: the counts, the placeholders, the templates that
    put the value first (at least one state or change), and values that are distinct, short, free of braces and not
    contained in one another."""
    if not isinstance(raw, dict) or not all(isinstance(raw.get(key), list) for key in ATTRIBUTE_KEYS[1:]):
        return None
    if not isinstance(raw.get("noun"), str) or not raw["noun"].strip():
        return None
    lists = {key: [item.strip() for item in raw[key] if isinstance(item, str)] for key in ATTRIBUTE_KEYS[1:]}
    if any(len(lists[key]) < count for key, count in COUNTS.items()):
        return None
    values = lists["values"][: COUNTS["values"]]
    if (
        len({value.lower() for value in values}) < len(values)
        or any(not value or "{" in value or "}" in value or value.lower() == UNKNOWN for value in values)
        or any(len(value.split()) > MAX_VALUE_WORDS for value in values)
        or any(a != b and a.lower() in b.lower() for a in values for b in values)
    ):
        return None
    rules = {
        "states": ({"entity", "value"}, {"entity", "value"}),
        "changes": ({"entity", "value"}, {"entity", "value", "old"}),
        "retractions": ({"entity"}, {"entity", "old"}),
        "questions": ({"entity"}, {"entity"}),
    }
    for key, (required, allowed) in rules.items():
        if not all(_valid_template(template, required, allowed) for template in lists[key]):
            return None
    if not any(_value_first(template) for key in VALUE_FIRST for template in lists[key]):
        return None
    return Attribute(raw["noun"].strip(), tuple(values), *(tuple(lists[key]) for key in ATTRIBUTE_KEYS[2:]))


def validate_profile(raw: dict, domain: str, kind: str, split: str, attributes: int, names: int) -> Profile | None:
    """The profile with its valid attributes, or None when fewer than `attributes` - 1 are valid or it has fewer
    than `names` distinct names; attributes whose nouns repeat keep the first."""
    if (
        not isinstance(raw, dict)
        or not isinstance(raw.get("names"), list)
        or not isinstance(raw.get("attributes"), list)
    ):
        return None
    given = [name.strip() for name in raw["names"] if isinstance(name, str) and name.strip()]
    given = [name for name in dict.fromkeys(given) if "{" not in name and "}" not in name]
    kept, nouns = [], set()
    for attribute in map(validate_attribute, raw["attributes"]):
        if attribute is not None and attribute.noun.lower() not in nouns:
            kept.append(attribute)
            nouns.add(attribute.noun.lower())
    if len(given) < names or len(kept) < attributes - 1:
        return None
    return Profile(domain, kind, split, tuple(given[:names]), tuple(kept[:attributes]))


def profile_record(profile: Profile) -> dict:
    return {
        "domain": profile.domain,
        "kind": profile.kind,
        "split": profile.split,
        "names": list(profile.names),
        "attributes": [asdict(attribute) for attribute in profile.attributes],
    }


def load_profiles(path: Path, split: str) -> list[Profile]:
    """The profiles of a `profiles` file that belong to the split."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    profiles = []
    for line in path.read_text().splitlines():
        raw = json.loads(line)
        if raw["split"] == split:
            attributes = tuple(
                Attribute(item["noun"], *(tuple(item[key]) for key in ATTRIBUTE_KEYS[1:]))
                for item in raw["attributes"]
            )
            profiles.append(Profile(raw["domain"], raw["kind"], raw["split"], tuple(raw["names"]), attributes))
    return profiles


def fill_template(template: str, **fields: str) -> tuple[str, int | None]:
    """The filled template, and where {value} starts in it, None if it has no {value}."""
    text = template.format(**fields)
    if "{value}" not in template:
        return text, None
    return text, len(template.split("{value}", 1)[0].format(**fields))


def build_episode(rng: random.Random, profiles: list[Profile], facts: int) -> Episode:
    """As memory.people.build_episode, with entities drawn from profiles, one name of each, in place of people:
    `facts` statements over about facts / 3 entities of different profiles, facts // 4 of them changed or retracted
    (half each), max(1, facts // 4) mentions or unrelated sentences; asks max(1, facts // 2) of the stated facts,
    max(1, facts // 8) attributes of mentioned entities that were never stated, and as many entities never
    mentioned. The notes never open with a value."""
    if facts < 1:
        raise ValueError(f"facts must be at least 1, got {facts}")
    cast_size, missing_size = math.ceil(facts / 3), max(1, facts // 8)
    chosen = rng.sample(profiles, cast_size + missing_size + 1)
    entities = {rng.choice(profile.names): profile for profile in chosen}
    if len(entities) < len(chosen):
        raise ValueError("two profiles drew the same name; the profiles file holds a name twice")
    names = list(entities)
    cast, missing, bystander = names[:cast_size], names[cast_size:-1], names[-1]
    cells = [(entity, index) for entity in cast for index in range(len(entities[entity].attributes))]
    if len(cells) < facts:
        raise ValueError(f"{cast_size} entities hold {len(cells)} attributes, fewer than the {facts} facts asked")
    cells = rng.sample(cells, facts)

    def spec(entity: str, index: int) -> Attribute:
        return entities[entity].attributes[index]

    states = []
    for entity, index in cells:
        attribute = spec(entity, index)
        value = rng.choice(attribute.values)
        text, at = fill_template(rng.choice(attribute.states), entity=entity, value=value)
        states.append(Note(text, "state", entity, attribute.noun, value, at))
    edits = {}
    for position in rng.sample(range(facts), facts // 4):
        state, (entity, index) = states[position], cells[position]
        attribute = spec(entity, index)
        if rng.random() < 0.5:
            template = rng.choice(attribute.retractions + GENERIC_RETRACTIONS)
            text, _ = fill_template(template, entity=entity, old=state.value, noun=attribute.noun)
            edits[position] = Note(text, "retraction", entity, attribute.noun)
        else:
            value = rng.choice([value for value in attribute.values if value != state.value])
            text, at = fill_template(rng.choice(attribute.changes), entity=entity, value=value, old=state.value)
            edits[position] = Note(text, "change", entity, attribute.noun, value, at)

    mentioned = sorted({entity for entity, _ in cells}) + [bystander]
    extras = []
    for _ in range(max(1, facts // 4)):
        if rng.random() < 0.5:
            extras.append(Note(rng.choice(MENTIONS).format(name=rng.choice(mentioned)), "mention"))
        else:
            extras.append(Note(rng.choice(FILLERS), "filler"))
    if not any(note.kind == "mention" and bystander in note.text for note in extras):
        mentioned.remove(bystander)
    notes = states + extras
    rng.shuffle(notes)
    if notes[0].value_at == 0:
        opener = next(i for i, note in enumerate(notes) if note.value_at != 0)
        notes[0], notes[opener] = notes[opener], notes[0]
    for position, edit in edits.items():
        after = next(i for i, note in enumerate(notes) if note is states[position])
        notes.insert(rng.randint(after + 1, len(notes)), edit)

    def ask(entity: str, attribute: Attribute, answer: str, kind: str) -> Question:
        return Question(rng.choice(attribute.questions).format(entity=entity), answer, kind, entity, attribute.noun)

    questions = []
    for position in rng.sample(range(facts), max(1, facts // 2)):
        state, edit = states[position], edits.get(position)
        attribute = spec(*cells[position])
        if edit is None:
            questions.append(ask(state.person, attribute, state.value, "once"))
        elif edit.kind == "change":
            questions.append(ask(state.person, attribute, edit.value, "overwritten"))
        else:
            questions.append(ask(state.person, attribute, UNKNOWN, "retracted"))
    stated = set(cells)
    unstated = [(entity, index) for entity in mentioned for index in range(len(entities[entity].attributes))]
    unstated = [cell for cell in unstated if cell not in stated]
    for entity, index in rng.sample(unstated, min(len(unstated), max(1, facts // 8))):
        questions.append(ask(entity, spec(entity, index), UNKNOWN, "absent_attribute"))
    for entity in missing:
        questions.append(ask(entity, rng.choice(entities[entity].attributes), UNKNOWN, "absent_person"))
    rng.shuffle(questions)
    return Episode(tuple(notes), tuple(questions))


def _types(client: Client, pool: ThreadPoolExecutor, args: argparse.Namespace) -> None:
    replies = pool.map(lambda domain: client.reply(TYPES_ASK.format(domain=domain, count=args.count), 1000), DOMAINS)
    with args.out.open("w") as file:
        for domain, reply in zip(DOMAINS, replies, strict=True):
            kinds = (parse_json(reply) or {}).get("types") or []
            kinds = [kind.strip() for kind in dict.fromkeys(kinds) if isinstance(kind, str) and kind.strip()]
            if not kinds:
                logger.warning(f"no types for {domain!r}")
            for index, kind in enumerate(kinds):
                file.write(json.dumps({"domain": domain, "kind": kind, "split": split_of_type(index)}) + "\n")
            logger.info(f"{domain}: {len(kinds)} types")


def _profiles(client: Client, pool: ThreadPoolExecutor, args: argparse.Namespace) -> None:
    types = [json.loads(line) for line in args.types.read_text().splitlines()]
    ask = {
        "count": args.count, "names": args.names, "attributes": args.attributes, "max_words": MAX_VALUE_WORDS,
        **COUNTS, "states_first": VALUE_FIRST["states"], "changes_first": VALUE_FIRST["changes"],
    }  # fmt: skip
    started, written, seen = time.monotonic(), 0, set()
    with args.out.open("w") as file:
        for start in range(0, len(types), args.chunk):
            chunk = types[start : start + args.chunk]
            replies = pool.map(
                lambda row: client.reply(PROFILES_ASK.format(kind=row["kind"], domain=row["domain"], **ask), 24000),
                chunk,
            )
            for row, reply in zip(chunk, replies, strict=True):
                for raw in (parse_json(reply) or {}).get("profiles") or []:
                    profile = validate_profile(
                        raw, row["domain"], row["kind"], row["split"], args.attributes, args.names
                    )
                    if profile is None or seen & {name.lower() for name in profile.names}:
                        continue
                    seen |= {name.lower() for name in profile.names}
                    file.write(json.dumps(profile_record(profile)) + "\n")
                    written += 1
            file.flush()
            logger.info(
                f"{min(start + args.chunk, len(types))} of {len(types)} types: {written} profiles, "
                f"{(time.monotonic() - started) / 60:.1f} min, {dict(client.usage)}"
            )


def _episodes(args: argparse.Namespace) -> None:
    profiles = load_profiles(args.profiles, args.split)
    facts = [int(count) for count in args.facts.split(",")]
    rng = random.Random(f"profiles-{args.split}-{args.facts}-{args.seed}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as file:
        for _ in range(args.episodes):
            file.write(json.dumps(build_episode(rng, profiles, rng.choice(facts)).record()) + "\n")
    logger.info(f"{args.episodes} episodes from {len(profiles)} {args.split} profiles in {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    types = commands.add_parser("types")
    types.add_argument("--count", type=int, default=20, help="types asked per domain")
    profiles = commands.add_parser("profiles")
    profiles.add_argument("--types", type=Path, required=True)
    profiles.add_argument("--count", type=int, default=3, help="profiles asked per type")
    profiles.add_argument("--names", type=int, default=3, help="names per profile")
    profiles.add_argument("--attributes", type=int, default=6, help="attributes asked per profile")
    profiles.add_argument("--chunk", type=int, default=64, help="types whose profiles are written together")
    for command in (types, profiles):
        command.add_argument("--backend", choices=tuple(BACKENDS), default="terra")
        command.add_argument("--workers", type=int, default=16, help="calls in flight at once")
        command.add_argument("--out", type=Path, required=True)
    episodes = commands.add_parser("episodes")
    episodes.add_argument("--profiles", type=Path, required=True)
    episodes.add_argument("--split", choices=SPLITS, required=True)
    episodes.add_argument("--facts", required=True, help="facts per episode, or a comma list drawn from per episode")
    episodes.add_argument("--episodes", type=int, required=True)
    episodes.add_argument("--seed", type=int, default=0)
    episodes.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command == "episodes":
        _episodes(args)
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    client = Client(BACKENDS[args.backend], timeout=900)
    with ThreadPoolExecutor(args.workers) as pool:
        (_types if args.command == "types" else _profiles)(client, pool, args)


if __name__ == "__main__":
    main()
