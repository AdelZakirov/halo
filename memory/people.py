"""Episodes of the memory task in plain English. The first session states facts about made-up people among sentences
that state none, then changes some facts and retracts others. The second session, which cannot see the first, asks
about them: the answer is the latest value, or "unknown" for a retracted fact, for an attribute never stated and for a
person never mentioned. The train and eval splits share no name and no sentence template:
    python -m memory.people --split eval --facts 16 --episodes 500 --out data/memory_people/eval-f16.jsonl
"""

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

UNKNOWN = "unknown"
SPLITS = ("train", "eval")
KINDS = ("once", "overwritten", "retracted", "absent_attribute", "absent_person")

FIRST_NAMES = (
    "Amara", "Bastian", "Celeste", "Dorian", "Elodie", "Fintan", "Greta", "Hamish", "Ines", "Joaquin",
    "Katja", "Leander", "Mirela", "Nikolai", "Odile", "Pavel", "Quentin", "Rosalind", "Soren", "Tamsin",
    "Ulrich", "Vesna", "Wendell", "Xiomara", "Yannick", "Zelda", "Anouk", "Bertil", "Cosima", "Dmitri",
    "Esme", "Florian", "Gisela", "Hector", "Ilse", "Jorund", "Klara", "Lorcan", "Maelle", "Nils",
    "Ottilie", "Piers", "Radka", "Sabine", "Teodor", "Ursula", "Viggo", "Winona", "Yusuf", "Zora",
    "Alvar", "Brigitte", "Casimir", "Dagny", "Emeric", "Fenna", "Gaspard", "Henrike", "Isidor", "Jolanda",
    "Kasimir", "Lieke", "Marten", "Noemi", "Osric", "Philippa", "Ragnar", "Svea", "Tobiah", "Una",
)  # fmt: skip
SURNAMES = (
    "Abernathy", "Brandvold", "Castellanos", "Drummond", "Eklund", "Fairweather", "Gallagher", "Halvorsen",
    "Iversen", "Jablonski", "Kowalczyk", "Lindqvist", "Marchetti", "Nakashima", "Okonkwo", "Pellegrini",
    "Quintero", "Rasmussen", "Szabo", "Thorvaldsen", "Underhill", "Varga", "Whitlock", "Yilmaz", "Zielinski",
    "Arkwright", "Bellweather", "Cavendish", "Delacroix", "Esterhazy", "Fitzgerald", "Grimaldi", "Hollister",
    "Ingersoll", "Jovanovic", "Kettering", "Lombardi", "Mortensen", "Novak", "Oyelaran", "Petrakis",
    "Quist", "Rutherford", "Sandoval", "Tremblay", "Uchida", "Vanderberg", "Wainwright", "Yamazaki", "Zubiri",
    "Ashdown", "Blackwood", "Coppola", "Dunmore", "Engstrom", "Ferreira", "Gustafsson", "Hargreaves",
    "Ibarra", "Kaminski", "Lachance", "Montague", "Nordstrom", "Ostrowski", "Pemberton", "Rosenthal",
)  # fmt: skip

CITIES = (
    "Lisbon", "Porto", "Krakow", "Gdansk", "Tallinn", "Riga", "Vilnius", "Helsinki", "Bergen", "Aarhus", "Ghent",
    "Utrecht", "Lyon", "Marseille", "Bilbao", "Valencia", "Seville", "Turin", "Bologna", "Naples", "Graz",
    "Salzburg", "Zurich", "Basel", "Leipzig", "Dresden", "Hamburg", "Bremen", "Brno", "Ljubljana", "Zagreb",
    "Sofia", "Varna", "Izmir", "Tbilisi", "Yerevan", "Almaty", "Tashkent", "Kazan", "Perm", "Osaka", "Sapporo",
    "Busan", "Taipei", "Hanoi", "Manila", "Perth", "Adelaide", "Auckland", "Wellington", "Calgary", "Halifax",
    "Denver", "Austin", "Portland", "Tucson", "Monterrey", "Lima", "Quito", "Cordoba",
)  # fmt: skip
COMPANIES = tuple(
    f"{first} {second}"
    for first in (
        "Bright",
        "Harbor",
        "Pine",
        "Nova",
        "Granite",
        "Silver",
        "Cedar",
        "Iron",
        "Maple",
        "Summit",
        "Falcon",
        "Orchid",
        "Willow",
        "Copper",
        "Lumen",
        "Tidewater",
        "Juniper",
        "Basalt",
        "Heron",
        "Quarry",
    )  # fmt: skip
    for second in ("Labs", "Logistics", "Foods", "Robotics", "Media", "Energy", "Studios", "Analytics", "Textiles")
)
JOBS = (
    "nurse", "architect", "electrician", "pharmacist", "accountant", "carpenter", "dentist", "pilot",
    "librarian", "translator", "chef", "plumber", "geologist", "veterinarian", "lawyer", "journalist",
    "firefighter", "baker", "surveyor", "optician", "paramedic", "economist", "florist", "tailor", "welder",
    "actuary", "biologist", "cartographer", "choreographer", "glassblower", "locksmith", "midwife", "notary",
    "oceanographer", "photographer", "physiotherapist", "radiologist", "sommelier", "statistician",
    "stonemason", "teacher", "urban planner", "zookeeper", "engineer", "animator",
)  # fmt: skip
UNIVERSITIES = tuple(
    f"{place} {kind}"
    for place in (
        "Northfield",
        "Ashbury",
        "Kingsley",
        "Wexford",
        "Linden",
        "Brightwater",
        "Stonebridge",
        "Elmwood",
        "Ravenscroft",
        "Moorland",
        "Clearwater",
        "Fairhaven",
        "Thornbury",
        "Westmere",
        "Oakridge",
        "Halden",
    )  # fmt: skip
    for kind in ("University", "Institute of Technology", "College")
)
PET_NAMES = (
    "Biscuit", "Pepper", "Mochi", "Luna", "Ziggy", "Juniper", "Pickles", "Waffles", "Olive", "Rusty", "Nutmeg",
    "Pixel", "Mango", "Basil", "Clover", "Domino", "Ginger", "Hazel", "Indigo", "Jasper", "Kiwi", "Lemon",
    "Noodle", "Oreo", "Peanut", "Quincy", "Rocket", "Sprout", "Toffee", "Velvet", "Wasabi", "Yoshi", "Zorro",
    "Bruno", "Coco", "Dexter", "Echo", "Fig", "Gizmo", "Honey", "Jelly", "Kona", "Loki", "Milo", "Nacho",
    "Otis", "Poppy",
)  # fmt: skip
HOBBIES = (
    "rock climbing", "chess", "pottery", "birdwatching", "salsa dancing", "woodworking", "astronomy", "kayaking",
    "knitting", "beekeeping", "fencing", "origami", "calligraphy", "sailing", "archery", "gardening", "juggling",
    "watercolour painting", "skateboarding", "surfing", "trail running", "baking bread", "playing the cello",
    "playing the drums", "model trains", "geocaching", "judo", "yoga", "rowing", "cross-country skiing",
    "embroidery", "stand-up comedy", "scuba diving", "table tennis", "mountain biking", "wine tasting",
)  # fmt: skip


@dataclass(frozen=True)
class Attribute:
    """Sentence templates take {name}, {value}, {a} (value's article), {old}, {a_old} (the value replaced) and
    {noun}. Every template list holds at least four, and every fourth goes to the eval split. The last four states
    and the last four changes put the value before the name."""

    noun: str
    values: tuple[str, ...]
    states: tuple[str, ...]
    changes: tuple[str, ...]
    retractions: tuple[str, ...]
    questions: tuple[str, ...]


ATTRIBUTES = {
    "city": Attribute(
        noun="home city",
        values=CITIES,
        states=(
            "{name} lives in {value}.",
            "{name} has an apartment in {value}.",
            "These days {name} calls {value} home.",
            "{name} is based in {value}.",
            "{name}'s home is in {value}.",
            "{value} is where {name} lives.",
            "{value} has been home to {name} for years.",
            "In {value}, {name} rents a small flat.",
            "The city of {value} is where {name} is based.",
        ),
        changes=(
            "{name} moved from {old} to {value}.",
            "{name} has relocated to {value}.",
            "{name} recently moved to {value}.",
            "{name} packed up and settled in {value}.",
            "{value} is the new home of {name}, who left {old}.",
            "{value} became {name}'s home after a move.",
            "Since the move, {value} is where {name} lives.",
            "A flat in {value} is where {name} lives now, after leaving {old}.",
        ),
        retractions=(
            "{name} moved out of {old} and has no fixed address right now.",
            "{name} gave up the place in {old} and is between homes.",
            "{name} sold the flat in {old} and is staying with different friends for now.",
            "{name} left {old}, and nobody knows where {name} lives now.",
        ),
        questions=(
            "Where does {name} live?",
            "Which city does {name} live in?",
            "What city is {name}'s home in?",
            "In which city is {name} based?",
        ),
    ),
    "employer": Attribute(
        noun="employer",
        values=COMPANIES,
        states=(
            "{name} works at {value}.",
            "{name} has a job at {value}.",
            "{name} is employed by {value}.",
            "{name} draws a salary from {value}.",
            "{name} works for {value}.",
            "{value} employs {name}.",
            "{value} is where {name} works.",
            "At {value}, {name} has a desk in the main office.",
            "{value} pays {name}'s salary.",
        ),
        changes=(
            "{name} left {old} and joined {value}.",
            "{name} now works at {value}.",
            "{name} switched employers and is at {value} now.",
            "{name} got hired by {value}.",
            "{value} hired {name} away from {old}.",
            "{value} is {name}'s new employer.",
            "Now {value} employs {name}, who left {old}.",
            "{value} took {name} on recently.",
        ),
        retractions=(
            "{name} quit {old} and is not working anywhere at the moment.",
            "{name} was laid off from {old} and has no employer now.",
            "{name} resigned from {old} and has not found a new job.",
            "{name} left {old} and is unemployed for now.",
        ),
        questions=(
            "Where does {name} work?",
            "Which company does {name} work for?",
            "Who employs {name}?",
            "What company is {name} employed at?",
        ),
    ),
    "job": Attribute(
        noun="job",
        values=JOBS,
        states=(
            "{name} works as {a} {value}.",
            "{name} is {a} {value}.",
            "By profession, {name} is {a} {value}.",
            "{name} has a career as {a} {value}.",
            "{name} earns a living as {a} {value}.",
            "As {a} {value}, {name} keeps busy hours.",
            "Working as {a} {value} is how {name} earns a living.",
            "Trained as {a} {value}, {name} works full time.",
            "The work of {a} {value} is what {name} does every day.",
        ),
        changes=(
            "{name} retrained and now works as {a} {value}.",
            "{name} stopped being {a_old} {old} and became {a} {value}.",
            "{name} changed careers to become {a} {value}.",
            "{name} is {a} {value} now, after a career change.",
            "Now {a} {value}, {name} has left the work of {a_old} {old} behind.",
            "After retraining as {a} {value}, {name} started a new career.",
            "Working as {a} {value} is {name}'s new career.",
            "Newly {a} {value}, {name} is enjoying the career change.",
        ),
        retractions=(
            "{name} stopped working as {a_old} {old} and has not settled on a new career.",
            "{name} is no longer {a_old} {old} and is figuring out what to do next.",
            "{name} gave up being {a_old} {old} and has no profession at the moment.",
            "{name} is no longer {a_old} {old}, and what {name} does now is unclear.",
        ),
        questions=(
            "What does {name} do for a living?",
            "What is {name}'s job?",
            "What is {name}'s profession?",
            "What line of work is {name} in?",
        ),
    ),
    "university": Attribute(
        noun="university",
        values=UNIVERSITIES,
        states=(
            "{name} studied at {value}.",
            "{name} graduated from {value}.",
            "{name} earned a degree at {value}.",
            "{name} went to university at {value}.",
            "{name} is a graduate of {value}.",
            "{value} is where {name} studied.",
            "{value} gave {name} a degree.",
            "At {value}, {name} earned a degree.",
            "{value} counts {name} among its graduates.",
        ),
        changes=(
            "Correction: {name} actually studied at {value}, not {old}.",
            "I mixed it up: {name} graduated from {value}.",
            "{name} transferred and finished the degree at {value}.",
            "Sorry, I was wrong before: {name} studied at {value}.",
            "Correction: {value}, not {old}, is where {name} studied.",
            "{value} is where {name} actually graduated.",
            "Sorry, {value} is the university {name} attended.",
            "{value} is the right school for {name}; I was wrong about {old}.",
        ),
        retractions=(
            "I am no longer sure that {name} studied at {old}, so ignore that.",
            "It turns out {name} never studied at {old}; I do not know where {name} studied.",
            "I confused {name} with someone else: the degree from {old} is not {name}'s.",
            "Disregard what I said about {name} studying at {old}.",
        ),
        questions=(
            "Where did {name} study?",
            "Which university did {name} attend?",
            "What school did {name} graduate from?",
            "Where did {name} get a degree?",
        ),
    ),
    "pet": Attribute(
        noun="pet",
        values=PET_NAMES,
        states=(
            "{name} has a dog named {value}.",
            "{name}'s cat is called {value}.",
            "{name} owns a parrot named {value}.",
            "{name} adopted a rabbit named {value}.",
            "{name} walks a dog called {value} every morning.",
            "{value} is the name of {name}'s dog.",
            "{value} is a cat that belongs to {name}.",
            "A parrot named {value} lives with {name}.",
            "{value}, a rabbit, was adopted by {name}.",
        ),
        changes=(
            "{old}, the pet {name} had, went to live with relatives, and {name} got a puppy named {value}.",
            "{name} now has a kitten called {value}.",
            "{name} adopted a new pet named {value}.",
            "{name}'s new pet is called {value}.",
            "{value} is the puppy {name} got after {old} went to live with relatives.",
            "{value} is {name}'s new kitten.",
            "A new pet named {value} now lives with {name}.",
            "{value} is what {name} called the new pet.",
        ),
        retractions=(
            "{old} went to live on a farm, and {name} has no pet now.",
            "{name} gave {old} to a neighbour and has no pet anymore.",
            "{name} found a new home for {old} and keeps no animals now.",
            "{name} no longer has a pet; {old} lives with a friend.",
        ),
        questions=(
            "What is the name of {name}'s pet?",
            "What is {name}'s pet called?",
            "What did {name} name the pet?",
            "What name does {name}'s pet have?",
        ),
    ),
    "hobby": Attribute(
        noun="hobby",
        values=HOBBIES,
        states=(
            "{name}'s hobby is {value}.",
            "{name} spends weekends on {value}.",
            "{name} is really into {value}.",
            "{name} loves {value}.",
            "In free time, {name} enjoys {value}.",
            "Weekends of {value} keep {name} happy.",
            "For fun, {value} is what {name} does.",
            "Lately {value} fills {name}'s free time.",
            "Hours of {value} are how {name} relaxes.",
        ),
        changes=(
            "{name} gave up {old} and took up {value}.",
            "{name}'s new hobby is {value}.",
            "{name} lost interest in {old} and switched to {value}.",
            "{name} switched from {old} to {value} as a hobby.",
            "These days {value} has replaced {old} as {name}'s hobby.",
            "Now {value} is {name}'s hobby.",
            "Lately {value} is what {name} does for fun instead of {old}.",
            "After {old}, {value} became {name}'s new hobby.",
        ),
        retractions=(
            "{name} gave up {old} and has no hobby these days.",
            "{name} has been too busy for {old} or any other hobby.",
            "{name} stopped {old} and has not found a new pastime.",
            "{name} quit {old} and does nothing for fun now.",
        ),
        questions=(
            "What is {name}'s hobby?",
            "What does {name} do for fun?",
            "How does {name} spend free time?",
            "What pastime does {name} have?",
        ),
    ),
}
GENERIC_RETRACTIONS = (
    "Please forget what I told you about {name}'s {noun}.",
    "Never mind what I said about {name}'s {noun}.",
    "What I said about {name}'s {noun} was wrong, so drop it.",
    "Scratch what I told you about {name}'s {noun}.",
)
MENTIONS = (
    "{name} called me yesterday.",
    "I ran into {name} at the station.",
    "{name} says hello.",
    "I had lunch with {name} today.",
    "{name} sent me a funny photo.",
    "I need to return a book to {name}.",
    "{name} was in a good mood today.",
    "I saw {name} at the market.",
)
FILLERS = (
    "It rained all week.",
    "The train was late again this morning.",
    "I finally finished that long novel.",
    "The new bakery on the corner is excellent.",
    "My laptop needs a new battery.",
    "The concert on Friday was sold out.",
    "I should water the plants more often.",
    "Traffic was terrible on the way home.",
    "The museum has a new exhibition on maps.",
    "I am trying to drink less coffee.",
    "We had a power cut last night.",
    "The park was full of runners today.",
    "I lost my umbrella somewhere.",
    "The library extended its opening hours.",
    "My neighbour is renovating the kitchen.",
    "The football match ended in a draw.",
)


@dataclass(frozen=True)
class Note:
    """One sentence of the first session. value is what the note leaves stored (None for a retraction and for a note
    that stores nothing), value_at where it starts in text."""

    text: str
    kind: str  # state, change, retraction, mention or filler
    person: str | None = None
    attribute: str | None = None
    value: str | None = None
    value_at: int | None = None


@dataclass(frozen=True)
class Question:
    text: str
    answer: str
    kind: str  # one of KINDS
    person: str
    attribute: str


@dataclass(frozen=True)
class Episode:
    notes: tuple[Note, ...]
    questions: tuple[Question, ...]

    def record(self) -> dict:
        """The first session as one text, each note's span in it and, for a note that stores a value, the value's
        span; then the questions."""
        notes, text, at = [], "", 0
        for note in self.notes:
            text += ("" if not text else " ") + note.text
            at = len(text) - len(note.text)
            entry = asdict(note) | {"span": [at, len(text)]}
            if note.value_at is not None:
                start = at + note.value_at
                entry["value_span"] = [start, start + len(note.value)]
            del entry["text"], entry["value_at"]
            notes.append(entry)
        return {"session": text, "notes": notes, "questions": [asdict(question) for question in self.questions]}


def in_context(notes: str, question: str) -> str:
    """One user message holding the notes and then the question."""
    return notes + "\n\n" + question


def split_of(items: tuple[str, ...], split: str) -> tuple[str, ...]:
    """Every fourth item belongs to eval, the rest to train."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    return tuple(item for i, item in enumerate(items) if (i % 4 == 3) == (split == "eval"))


def names_of(split: str) -> list[str]:
    """Full names whose first name and surname both belong to the split, so the splits share no name at all."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    start = SPLITS.index(split)
    return [f"{first} {last}" for first in FIRST_NAMES[start::2] for last in SURNAMES[start::2]]


def _article(word: str) -> str:
    return "an" if word[0] in "aeiou" else "a"


def fill_template(template: str, **fields: str) -> tuple[str, int | None]:
    """The filled template, and where {value} starts in it, None if it has no {value}."""
    if "value" in fields:
        fields["a"] = _article(fields["value"])
    if "old" in fields:
        fields["a_old"] = _article(fields["old"])
    text = template.format(**fields)
    if "{value}" not in template:
        return text, None
    return text, len(template.split("{value}", 1)[0].format(**fields))


def build_episode(rng: random.Random, facts: int, split: str) -> Episode:
    """`facts` statements spread over about facts / 3 people, facts // 4 of them changed or retracted (half each)
    after they are stated, max(1, facts // 4) mentions or unrelated sentences. Asks max(1, facts // 2) of the stated
    facts, max(1, facts // 8) attributes of mentioned people that were never stated, and as many people never
    mentioned."""
    if facts < 1:
        raise ValueError(f"facts must be at least 1, got {facts}")
    names = names_of(split)
    cast_size, missing_size = math.ceil(facts / 3), max(1, facts // 8)
    people = rng.sample(names, cast_size + missing_size + 1)
    cast, missing, bystander = people[:cast_size], people[cast_size:-1], people[-1]
    cells = rng.sample([(person, attribute) for person in cast for attribute in ATTRIBUTES], facts)

    states = []
    for person, attribute in cells:
        value = rng.choice(ATTRIBUTES[attribute].values)
        text, at = fill_template(rng.choice(split_of(ATTRIBUTES[attribute].states, split)), name=person, value=value)
        states.append(Note(text, "state", person, attribute, value, at))
    edits = {}
    for index in rng.sample(range(facts), facts // 4):
        state = states[index]
        spec = ATTRIBUTES[state.attribute]
        if rng.random() < 0.5:
            template = rng.choice(split_of(spec.retractions, split) + split_of(GENERIC_RETRACTIONS, split))
            text, _ = fill_template(template, name=state.person, old=state.value, noun=spec.noun)
            edits[index] = Note(text, "retraction", state.person, state.attribute)
        else:
            value = rng.choice([value for value in spec.values if value != state.value])
            template = rng.choice(split_of(spec.changes, split))
            text, at = fill_template(template, name=state.person, value=value, old=state.value)
            edits[index] = Note(text, "change", state.person, state.attribute, value, at)

    mentioned = sorted({person for person, _ in cells}) + [bystander]
    extras = []
    for _ in range(max(1, facts // 4)):
        if rng.random() < 0.5:
            extras.append(Note(rng.choice(split_of(MENTIONS, split)).format(name=rng.choice(mentioned)), "mention"))
        else:
            extras.append(Note(rng.choice(split_of(FILLERS, split)), "filler"))
    if not any(note.kind == "mention" and bystander in note.text for note in extras):
        mentioned.remove(bystander)
    notes = states + extras
    rng.shuffle(notes)
    for index, edit in edits.items():
        after = next(i for i, note in enumerate(notes) if note is states[index])
        notes.insert(rng.randint(after + 1, len(notes)), edit)

    def ask(person: str, attribute: str, answer: str, kind: str) -> Question:
        template = rng.choice(split_of(ATTRIBUTES[attribute].questions, split))
        return Question(template.format(name=person), answer, kind, person, attribute)

    questions = []
    for index in rng.sample(range(facts), max(1, facts // 2)):
        state, edit = states[index], edits.get(index)
        if edit is None:
            questions.append(ask(state.person, state.attribute, state.value, "once"))
        elif edit.kind == "change":
            questions.append(ask(state.person, state.attribute, edit.value, "overwritten"))
        else:
            questions.append(ask(state.person, state.attribute, UNKNOWN, "retracted"))
    stated = set(cells)
    unstated = [(person, attribute) for person in mentioned for attribute in ATTRIBUTES]
    unstated = [cell for cell in unstated if cell not in stated]
    for person, attribute in rng.sample(unstated, min(len(unstated), max(1, facts // 8))):
        questions.append(ask(person, attribute, UNKNOWN, "absent_attribute"))
    for person in missing:
        questions.append(ask(person, rng.choice(list(ATTRIBUTES)), UNKNOWN, "absent_person"))
    rng.shuffle(questions)
    return Episode(tuple(notes), tuple(questions))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--facts", type=int, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rng = random.Random(f"{args.split}-{args.facts}-{args.seed}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as file:
        for _ in range(args.episodes):
            file.write(json.dumps(build_episode(rng, args.facts, args.split).record()) + "\n")


if __name__ == "__main__":
    main()
