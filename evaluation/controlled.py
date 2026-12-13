"""Controlled planted-fact benchmark generator (PRD "Controlled" dataset). Deterministic, torch-free.

Each conversation is template filler chat with personal facts planted at known token positions,
so whether a fact has been evicted from the C=2048 streaming cache is known by construction (and
re-measured by the runner as the "stratum"). Every conversation has 5 questions, asked at the end
of the full conversation (history_cutoff=None):

  recent        fact planted in the last ~250-1300 tokens (still resident in the cache)
  unanswerable  "absent": the attribute is never mentioned; or "near_miss": the user's own value is
                mentioned but the question asks about someone else's (e.g. my sister's locker code)
  + 3 of the 5 old-fact types (rotating, so each type gets 30 of 250 questions):
  old           fact stated once, early (evicted); question reuses the statement's wording
  paraphrase    same, but the question avoids the statement's wording (tests lexical vs semantic)
  distractor    the same attribute for another person is planted next to the user's fact
  repeated      the fact is stated three times (an exact repeat and a reworded one): tests dedup
  correction    an early value is later updated (both evicted); the answer is the new value

Unasked "irrelevant" facts (other attributes, for the user or other people) are planted throughout.
Integrity checks run on every conversation: gold facts sit where their category says (by token
count), and each answerable question's answer appears in its gold messages and in no other message.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .datasets import SCHEMA_VERSION, Conversation, Dataset, Question, Turn
from .metrics import contains_answer

GENERATOR_VERSION = "controlled-v1"
OLD_TYPES = ("old", "paraphrase", "distractor", "repeated", "correction")
CATEGORIES = OLD_TYPES + ("recent", "unanswerable")
TokenCounter = Callable[[str, str], int]          # (role, text) -> tokens the message adds to the cache

# ====================================================================== value pools
_FIRST = ["Biscuit", "Pepper", "Mochi", "Juniper", "Waffles", "Clementine", "Pickle", "Sprout", "Nimbus",
          "Paprika", "Truffle", "Marzipan", "Bramble", "Tofu", "Ziggy", "Hazel", "Noodle", "Gizmo"]
_SURNAME = ["Okafor", "Lindqvist", "Marchetti", "Szabo", "Haddad", "Nakamura", "Brennan", "Ferreira",
            "Kowalski", "Abernathy", "Delacroix", "Varga", "Oyelaran", "Castellanos", "Thorsen", "Mbeki"]
_PERSON = ["Imogen", "Teodor", "Priyanka", "Lucian", "Marisol", "Anselm", "Rosalind", "Desmond", "Ottilie",
           "Cassius", "Wilhelmina", "Thaddeus", "Esperanza", "Leopold", "Henrietta", "Bartholomew"]
_WEEKDAY = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
_CITY = ["Lisbon", "Tallinn", "Ljubljana", "Valparaiso", "Hobart", "Trondheim", "Cartagena", "Kraków",
         "Montevideo", "Gdansk", "Bergen", "Porto", "Antwerp", "Salzburg", "Adelaide", "Halifax"]
_FOOD = ["peanuts", "shellfish", "sesame", "kiwi", "mustard", "buckwheat", "lupin", "celery"]
_CAR = [("Subaru Outback", "Outback"), ("Mazda Miata", "Miata"), ("Volvo XC40", "XC40"),
        ("Toyota Prius", "Prius"), ("Skoda Octavia", "Octavia"), ("Toyota Tacoma", "Tacoma"),
        ("Ford Maverick", "Maverick"), ("Hyundai Kona", "Kona"), ("Subaru Crosstrek", "Crosstrek")]
_BOOK = ["The Glass Orchard", "Salt and Lanterns", "The Quiet Cartographer", "A Winter of Kites",
         "The Paper Lighthouse", "Rivers Under Snow", "The Copper Garden", "Letters to Halden",
         "The Ninth Orchard Road", "Moths of the Archive", "The Tin Astronomer", "Harbor of Small Hours"]
_COMPANY = [("Northwind Robotics", "Northwind"), ("Bluefin Analytics", "Bluefin"), ("Larkspur Health", "Larkspur"),
            ("Tidewater Logistics", "Tidewater"), ("Quillstone Media", "Quillstone"),
            ("Ironbark Energy", "Ironbark"), ("Pinecrest Labs", "Pinecrest"), ("Saltmarsh Design", "Saltmarsh")]
_MONTH = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]
_COLOR = ["teal", "maroon", "mustard yellow", "lavender", "olive green", "burnt orange", "navy blue", "coral"]
_INSTRUMENT = ["cello", "banjo", "oboe", "ukulele", "accordion", "harp", "trombone", "mandolin"]
_DRINK = ["cortado", "flat white", "chai latte", "cold brew", "matcha latte", "macchiato", "iced americano"]
_TEAM = ["the Seattle Sounders", "Celtic", "Borussia Dortmund", "the Portland Thorns", "Ajax", "Napoli"]
_NEIGHBORHOOD = ["Fernwood", "Larchmont", "Kingsgate", "Bellhaven", "Ashby Heights", "Millbrook", "Riverside Flats"]
_WIFI_WORD = ["lantern", "pelican", "marble", "cobalt", "thistle", "glacier", "saffron", "harbor"]
_LETTERS = "ABCDEFGHJKLMNPRSTUVWXYZ"
_WHO = ["sister", "brother", "neighbor", "roommate", "coworker", "cousin", "mom", "dad", "best friend", "boss"]


def _value(pool: str, rng: random.Random) -> Tuple[str, List[str]]:
    """(text used in the conversation, accepted answer aliases)."""
    if pool == "code4":
        v = str(rng.randint(1000, 9999)); return v, [v]
    if pool == "room":
        v = str(rng.randint(120, 989)); return v, [v]
    if pool == "pet":
        v = rng.choice(_FIRST); return v, [v]
    if pool == "surname":
        v = rng.choice(_SURNAME); return v, [v]
    if pool == "person":
        v = rng.choice(_PERSON); return v, [v]
    if pool == "weekday":
        v = rng.choice(_WEEKDAY); return v, [v]
    if pool == "time":
        h, m = rng.randint(5, 9), rng.choice([5, 10, 20, 25, 35, 40, 50, 55])
        v = f"{h}:{m:02d}"; return f"{v} am", [v]
    if pool == "race":
        v = f"{rng.randint(41, 59)}:{rng.randint(0, 59):02d}"; return v, [v]
    if pool == "city":
        v = rng.choice(_CITY); return v, [v]
    if pool == "food":
        v = rng.choice(_FOOD); return v, [v]
    if pool == "car":
        v, short = rng.choice(_CAR); return v, [v, short]
    if pool == "book":
        v = rng.choice(_BOOK); return v, [v, v[4:] if v.startswith("The ") else v]
    if pool == "company":
        v, short = rng.choice(_COMPANY); return v, [v, short]
    if pool == "amount":
        n = rng.randint(12, 89) * 100
        return f"${n:,}", [f"{n:,}", str(n)]
    if pool == "plate":
        v = f"{rng.randint(2, 9)}{''.join(rng.choice(_LETTERS) for _ in range(3))}{rng.randint(100, 999)}"
        return v, [v]
    if pool == "wifi":
        v = f"{rng.choice(_WIFI_WORD)}{rng.randint(10, 99)}"; return v, [v]
    if pool == "date":
        mo, d = rng.choice(_MONTH), rng.randint(3, 28)
        suf = "th" if 4 <= d <= 20 or 24 <= d <= 30 else {1: "st", 2: "nd", 3: "rd"}.get(d % 10, "th")
        return f"{mo} {d}", [f"{mo} {d}", f"{d} {mo}", f"{mo} {d}{suf}", f"{d}{suf} of {mo}"]
    if pool == "flight":
        v = f"{rng.choice(['UA', 'DL', 'AA', 'BA', 'LH', 'AF'])} {rng.randint(100, 989)}"
        return v, [v, v.replace(" ", "")]
    if pool == "color":
        v = rng.choice(_COLOR); return v, [v]
    if pool == "instrument":
        v = rng.choice(_INSTRUMENT); return v, [v]
    if pool == "drink":
        v = rng.choice(_DRINK); return v, [v]
    if pool == "team":
        v = rng.choice(_TEAM); return v, [v, v[4:] if v.startswith("the ") else v]
    if pool == "neighborhood":
        v = rng.choice(_NEIGHBORHOOD); return v, [v]
    raise KeyError(pool)


# ====================================================================== fact slots
@dataclass(frozen=True)
class Slot:
    key: str
    pool: str
    say: Tuple[str, str]      # two wordings of the user's own fact ({v})
    other: str                # the same attribute for someone else ({who}, {v})
    update: str               # the user's value changed ({v})
    q: str                    # question reusing the statement's wording
    pq: str                   # paraphrased question (avoids the statement's key words)
    nq: str                   # the same question about someone else ({who})
    exclude_who: Tuple[str, ...] = ()   # relations for which nq would be the user's own question


S = Slot
SLOTS: List[Slot] = [
    S("gym_locker", "code4", ("My gym locker code is {v}.", "Just so you know, the code on my gym locker is {v}."),
      "My {who}'s gym locker code is {v}.", "Quick update: the gym reassigned me, my locker code is now {v}.",
      "What is my gym locker code?", "Which digits open my storage spot at the fitness club?",
      "What is my {who}'s gym locker code?"),
    S("garage_code", "code4", ("The code for our garage door is {v}.", "Our garage door opens with the code {v}."),
      "My {who}'s garage door code is {v}.", "We reset the garage door, the new code is {v}.",
      "What is the code for our garage door?", "What do I punch in to get the car out of the house?",
      "What is my {who}'s garage door code?"),
    S("bike_lock", "code4", ("My bike lock combination is {v}.", "The combination on my bike lock is {v}."),
      "My {who}'s bike lock combination is {v}.", "I changed my bike lock combination, it's {v} now.",
      "What is my bike lock combination?", "Which numbers unchain my bicycle?",
      "What is my {who}'s bike lock combination?"),
    S("alarm_code", "code4", ("Our home alarm code is {v}.", "The alarm at home is disarmed with {v}."),
      "My {who}'s home alarm code is {v}.", "The security company changed our home alarm code to {v}.",
      "What is our home alarm code?", "What do I enter to stop the house from beeping when I come in?",
      "What is my {who}'s home alarm code?"),
    S("hotel_room", "room", ("For the conference trip my hotel room is {v}.", "I'm staying in hotel room {v} for the conference."),
      "My {who} is in hotel room {v} for the conference.", "They moved me, my conference hotel room is now {v}.",
      "What is my hotel room for the conference?", "Where am I sleeping during the work event?",
      "What hotel room is my {who} in for the conference?"),
    S("apartment", "room", ("I live in apartment {v}.", "My apartment number is {v}."),
      "My {who} lives in apartment {v}.", "We moved within the building, I'm in apartment {v} now.",
      "What is my apartment number?", "Which unit of the building is my home?",
      "What apartment does my {who} live in?"),
    S("storage_unit", "room", ("My storage unit is number {v}.", "The storage unit I rent is number {v}."),
      "My {who}'s storage unit is number {v}.", "I switched to a bigger storage unit, it's number {v}.",
      "What is my storage unit number?", "Where do I keep the boxes I couldn't fit at home?",
      "What is my {who}'s storage unit number?"),
    S("cat_name", "pet", ("My cat is named {v}.", "Our cat's name is {v}."),
      "My {who}'s cat is named {v}.", "We renamed the cat, she goes by {v} now.",
      "What is my cat's name?", "What do I call my kitty?", "What is my {who}'s cat named?"),
    S("dog_name", "pet", ("My dog is called {v}.", "Our dog's name is {v}."),
      "My {who}'s dog is called {v}.", "We started calling the dog {v} instead.",
      "What is my dog called?", "What's the name of my puppy?", "What is my {who}'s dog called?"),
    S("plant_name", "pet", ("I named my fiddle-leaf fig {v}.", "My fiddle-leaf fig is called {v}."),
      "My {who} named their fiddle-leaf fig {v}.", "I renamed my fiddle-leaf fig to {v}.",
      "What did I name my fiddle-leaf fig?", "What's my big leafy houseplant called?",
      "What did my {who} name their fiddle-leaf fig?"),
    S("dentist_day", "weekday", ("My dentist appointment is on {v}.", "I have the dentist on {v}."),
      "My {who}'s dentist appointment is on {v}.", "The dentist moved my appointment to {v}.",
      "What day is my dentist appointment?", "When do I get my teeth checked?",
      "What day is my {who}'s dentist appointment?"),
    S("haircut_day", "weekday", ("My haircut is booked for {v}.", "I'm getting my hair cut on {v}."),
      "My {who}'s haircut is booked for {v}.", "The salon rescheduled my haircut to {v}.",
      "What day is my haircut booked for?", "When am I seeing the barber?",
      "What day is my {who}'s haircut?"),
    S("book_club_day", "weekday", ("My book club meets on {v}.", "Book club is on {v} this month."),
      "My {who}'s book club meets on {v}.", "Book club got moved to {v}.",
      "What day does my book club meet?", "When is the reading group gathering?",
      "What day does my {who}'s book club meet?"),
    S("train_time", "time", ("My train to work leaves at {v}.", "I catch the {v} train to work."),
      "My {who}'s train to work leaves at {v}.", "With the new timetable my train to work leaves at {v}.",
      "What time does my train to work leave?", "When does my morning commute depart?",
      "What time does my {who}'s train to work leave?"),
    S("race_time", "race", ("My best 10k time is {v}.", "I ran my fastest 10k in {v}."),
      "My {who}'s best 10k time is {v}.", "New personal record: my best 10k time is now {v}.",
      "What is my best 10k time?", "How quickly did I finish my fastest ten kilometer run?",
      "What is my {who}'s best 10k time?"),
    S("flight", "flight", ("My flight to the wedding is {v}.", "I booked flight {v} for the wedding."),
      "My {who} is on flight {v} to the wedding.", "The airline rebooked me for the wedding on flight {v}.",
      "What is my flight to the wedding?", "Which plane am I taking to the ceremony?",
      "What flight is my {who} taking to the wedding?"),
    S("hometown", "city", ("I grew up in {v}.", "My hometown is {v}."),
      "My {who} grew up in {v}.", "Correction, I actually spent my childhood in {v}.",
      "Where did I grow up?", "Which place was I raised in as a kid?", "Where did my {who} grow up?"),
    S("vacation", "city", ("Next summer I'm traveling to {v}.", "I'm planning a summer trip to {v}."),
      "My {who} is traveling to {v} next summer.", "Change of plans, next summer I'm going to {v}.",
      "Where am I traveling next summer?", "What's my holiday destination this year?",
      "Where is my {who} traveling next summer?"),
    S("doctor", "surname", ("My family doctor is Dr. {v}.", "I see Dr. {v} for checkups."),
      "My {who}'s family doctor is Dr. {v}.", "I switched practices, my family doctor is Dr. {v} now.",
      "Who is my family doctor?", "Which physician looks after my health?", "Who is my {who}'s family doctor?"),
    S("piano_teacher", "person", ("My piano teacher is called {v}.", "I take piano lessons with {v}."),
      "My {who}'s piano teacher is called {v}.", "I changed piano teachers, I study with {v} now.",
      "Who is my piano teacher?", "Who gives me keyboard lessons?", "Who is my {who}'s piano teacher?"),
    S("allergy", "food", ("I'm allergic to {v}.", "I have an allergy to {v}."),
      "My {who} is allergic to {v}.", "The allergist retested me, it turns out I'm allergic to {v}.",
      "What am I allergic to?", "Which food gives me a bad reaction?", "What is my {who} allergic to?"),
    S("car", "car", ("I drive a {v}.", "My car is a {v}."),
      "My {who} drives a {v}.", "I traded in my old car, I drive a {v} now.",
      "What car do I drive?", "What vehicle do I own?", "What car does my {who} drive?"),
    S("book", "book", ("I'm currently reading {v}.", "The book I'm reading right now is {v}."),
      "My {who} is reading {v}.", "I put that one down, now I'm reading {v}.",
      "What book am I currently reading?", "Which novel is on my nightstand these days?",
      "What book is my {who} reading?"),
    S("employer", "company", ("I work at {v}.", "My employer is {v}."),
      "My {who} works at {v}.", "I accepted a new job, I work at {v} now.",
      "Where do I work?", "Which company pays my salary?", "Where does my {who} work?"),
    S("savings", "amount", ("I'm saving {v} for a new laptop.", "My laptop savings goal is {v}."),
      "My {who} is saving {v} for a new laptop.", "I raised my laptop savings goal to {v}.",
      "How much am I saving for a new laptop?", "What's my target budget for the new computer?",
      "How much is my {who} saving for a new laptop?"),
    S("plate", "plate", ("My license plate is {v}.", "The plate on my car reads {v}."),
      "My {who}'s license plate is {v}.", "I got new plates, my license plate is {v} now.",
      "What is my license plate?", "What's written on my vehicle registration tag?",
      "What is my {who}'s license plate?"),
    S("wifi", "wifi", ("Our home wifi password is {v}.", "The wifi password at our place is {v}."),
      "My {who}'s wifi password is {v}.", "I changed our home wifi password to {v}.",
      "What is our home wifi password?", "What do guests type in to get online at our house?",
      "What is my {who}'s wifi password?"),
    S("anniversary", "date", ("Our wedding anniversary is on {v}.", "We got married on {v}."),
      "My {who}'s wedding anniversary is on {v}.", "I mixed it up, our wedding anniversary is actually {v}.",
      "When is our wedding anniversary?", "On what date did we tie the knot?",
      "When is my {who}'s wedding anniversary?"),
    S("mom_birthday", "date", ("My mom's birthday is on {v}.", "Mom celebrates her birthday on {v}."),
      "My {who}'s birthday is on {v}.", "I had it wrong, my mom's birthday is {v}.",
      "When is my mom's birthday?", "What date should I call my mother to celebrate?",
      "When is my {who}'s birthday?", ("mom",)),
    S("color", "color", ("My favorite color is {v}.", "The color I like best is {v}."),
      "My {who}'s favorite color is {v}.", "These days my favorite color is {v}.",
      "What is my favorite color?", "Which shade do I like most?", "What is my {who}'s favorite color?"),
    S("instrument", "instrument", ("I'm learning to play the {v}.", "I started {v} lessons."),
      "My {who} is learning the {v}.", "I switched instruments, I'm learning the {v} now.",
      "What instrument am I learning to play?", "What am I taking music lessons for?",
      "What instrument is my {who} learning?"),
    S("coffee", "drink", ("My usual coffee order is a {v}.", "At the cafe I always order a {v}."),
      "My {who}'s usual coffee order is a {v}.", "I changed my usual coffee order to a {v}.",
      "What is my usual coffee order?", "What do I normally get when I stop for caffeine?",
      "What is my {who}'s usual coffee order?"),
    S("team", "team", ("My favorite soccer team is {v}.", "I root for {v} in soccer."),
      "My {who}'s favorite soccer team is {v}.", "I switched allegiance, my favorite soccer team is {v} now.",
      "What is my favorite soccer team?", "Which football club do I cheer for?",
      "What is my {who}'s favorite soccer team?"),
    S("neighborhood", "neighborhood", ("I just moved to the {v} neighborhood.", "My new place is in {v}."),
      "My {who} just moved to {v}.", "The deal fell through, I'm moving to {v} instead.",
      "Which neighborhood did I move to?", "What part of town is my new home in?",
      "Which neighborhood did my {who} move to?"),
]
SLOT_BY_KEY = {s.key: s for s in SLOTS}

_ACKS = ["Got it, I'll keep that in mind.", "Noted, thanks for telling me.", "Okay, good to know!",
         "Thanks, I've got that.", "Understood."]

# ====================================================================== filler chat
# No digits, weekdays, months, or any pool value appears in filler (checked per conversation).
_TOPICS: Dict[str, Dict[str, List[str]]] = {
    "cooking": {"n": ["a lentil soup", "sourdough bread", "roasted vegetables", "a mild curry", "a tomato sauce",
                      "pancakes", "a mushroom risotto", "dumplings"],
                "tip": ["Low heat and patience usually make the biggest difference.",
                        "Tasting as you go is the easiest way to get the seasoning right.",
                        "A squeeze of lemon at the end can brighten almost anything.",
                        "Prepping everything before you start makes the cooking calmer."]},
    "hiking": {"n": ["a forest trail", "the ridge path", "a lakeside loop", "a hill near the river",
                     "the coastal walk", "a muddy valley route"],
               "tip": ["Layers help a lot because the weather on a slope changes quickly.",
                       "Starting early means quieter trails and cooler air.",
                       "Good socks matter almost as much as good boots.",
                       "Bringing more water than you think you need is always wise."]},
    "movies": {"n": ["an old western", "a slow documentary", "a heist comedy", "a quiet drama",
                     "an animated film", "a science fiction epic"],
               "tip": ["Watching with subtitles can make the dialogue easier to follow.",
                       "Sometimes a second viewing reveals details you missed the first time.",
                       "Reading about how it was made can add a lot afterwards.",
                       "Short films are a nice option when you only have a little time."]},
    "gardening": {"n": ["tomato seedlings", "a herb box", "climbing beans", "lettuce", "a compost pile",
                        "some sunflowers"],
                  "tip": ["Watering in the morning helps the soil stay moist through the day.",
                          "Mulch keeps weeds down and holds moisture in.",
                          "Rotating where you plant things keeps the soil healthier.",
                          "Checking the leaves underneath often catches pests early."]},
    "music": {"n": ["a jazz record", "an indie album", "a choir piece", "some film scores", "a folk playlist",
                    "a live concert recording"],
              "tip": ["Listening on decent headphones can change how a record feels.",
                      "Going back to an artist's early work often explains their later style.",
                      "A playlist for a specific mood can be surprisingly useful.",
                      "Live versions sometimes have energy the studio takes lack."]},
    "reading": {"n": ["a mystery novel", "a history book", "some short stories", "a travel memoir",
                      "a poetry collection", "a biography"],
                "tip": ["Reading a few pages before bed is an easy habit to keep.",
                        "Keeping a small notebook for favorite lines can be rewarding.",
                        "It's fine to abandon a book that isn't working for you.",
                        "Audiobooks can fill commutes and chores nicely."]},
    "weather": {"n": ["the drizzle", "the cold wind", "a foggy morning", "the heat this afternoon",
                      "a thunderstorm", "the first frost"],
                "tip": ["A warm drink and a blanket make grey days much nicer.",
                        "Checking the forecast the night before saves some surprises.",
                        "A small umbrella in your bag is rarely a bad idea.",
                        "Changing light through the seasons affects energy more than people expect."]},
    "fitness": {"n": ["a stretching routine", "swimming laps", "a beginner yoga video", "some stair climbing",
                      "a long walk", "rowing on the machine"],
                "tip": ["Consistency matters more than intensity when building a habit.",
                        "Rest days are part of training, not a break from it.",
                        "Warming up properly lowers the risk of small injuries.",
                        "Tracking how you feel can be more useful than tracking numbers."]},
    "board games": {"n": ["a cooperative card game", "a long strategy game", "a word game", "a trivia night",
                          "a puzzle box", "a quick dice game"],
                    "tip": ["Teaching the rules with a practice round keeps everyone engaged.",
                            "Shorter games work well when people are tired.",
                            "Cooperative games are great for mixed experience levels.",
                            "A snack break halfway can save a long game night."]},
    "art": {"n": ["a watercolor sketch", "a museum exhibit", "some charcoal drawings", "a pottery class",
                  "street murals", "a photography book"],
            "tip": ["Small daily sketches build skill faster than rare long sessions.",
                    "Visiting a gallery slowly, room by room, makes it less tiring.",
                    "Copying a master's work is a classic way to learn technique.",
                    "Natural light is the kindest for judging colors."]},
}
_U = ["I tried {n} recently and it turned out {adj}.", "Have you got any thoughts on {n}?",
      "I've been thinking about {n} quite a bit lately.", "A friend keeps recommending {n} to me.",
      "Honestly, {n} was the highlight of my week.", "I'm not sure whether {n} is worth the effort.",
      "Do people usually enjoy {n}, or is it just me?", "I spent the evening on {n}, which felt {adj}.",
      "Something about {n} always makes me relax.", "I want to get better at {n} this season."]
_ADJ = ["better than expected", "a bit disappointing", "surprisingly fun", "pretty relaxing", "harder than I thought",
        "really satisfying", "just okay", "lovely"]
_A_OPEN = ["That sounds {adj2}.", "I can see why you'd feel that way.", "What a nice way to spend some time.",
           "It's great that you're exploring that.", "Plenty of people feel the same way about it."]
_ADJ2 = ["wonderful", "like a good plan", "really pleasant", "fun", "worth continuing"]
_A_CLOSE = ["Let me know how it goes next time.", "Do you want a few more ideas about it?",
            "It could be nice to share it with someone too.", "Small steps tend to add up over time.", ""]


def _filler_session(rng: random.Random, n_turns: int) -> List[Tuple[str, str]]:
    topic = _TOPICS[rng.choice(sorted(_TOPICS))]
    out = []
    for i in range(n_turns):
        if i % 2 == 0:
            text = " ".join(rng.choice(_U).format(n=rng.choice(topic["n"]), adj=rng.choice(_ADJ))
                            for _ in range(rng.choice((1, 1, 2))))
            out.append(("user", text))
        else:
            parts = [rng.choice(_A_OPEN).format(adj2=rng.choice(_ADJ2)), rng.choice(topic["tip"]),
                     rng.choice(_A_CLOSE)]
            out.append(("assistant", " ".join(p for p in parts if p)))
    return out


# ====================================================================== generation
@dataclass
class _Msg:
    role: str
    text: str
    session: int
    fact: Optional[str] = None      # tag for planted facts (for checks / raw metadata)


@dataclass
class _Event:
    pos: Tuple[str, float]          # ("frac", f) from the start or ("tail", tokens) from the end
    order: int
    msgs: List[_Msg]


def _make_conversation(i: int, cats: Sequence[str], unans_kind: str, rng: random.Random,
                       count: TokenCounter, cfg: Dict) -> Tuple[List[Turn], List[Question], Dict]:
    cid = f"ctl-{i:03d}"
    split = "dev" if i < cfg["n_dev_conversations"] else "test"
    target = rng.randint(cfg["min_tokens"], cfg["max_tokens"])

    # ---- filler until the target length
    filler: List[_Msg] = []
    total, sess = 0, 0
    while total < target:
        for role, text in _filler_session(rng, rng.randint(6, 14)):
            filler.append(_Msg(role, text, sess))
            total += count(role, text)
        sess += 1

    # ---- choose slots and values
    slots = rng.sample(SLOTS, len(SLOTS))
    used: Dict[str, List[str]] = {}

    def draw(pool: str) -> Tuple[str, List[str]]:
        for _ in range(200):
            v, aliases = _value(pool, rng)
            if v not in used.setdefault(pool, []):
                used[pool].append(v)
                return v, aliases
        raise RuntimeError(f"value pool {pool} exhausted")

    events: List[_Event] = []
    questions: List[Question] = []
    order = [0]

    def ev(pos, *msgs):
        order[0] += 1
        events.append(_Event(pos, order[0], list(msgs)))

    def fact(role_text: str, tag: str) -> _Msg:
        return _Msg("user", role_text, -1, tag)

    def maybe_ack(msgs: List[_Msg]) -> List[_Msg]:
        if rng.random() < cfg["ack_prob"]:
            msgs.append(_Msg("assistant", rng.choice(_ACKS), -1))
        return msgs

    old_f = lambda lo=0.03, hi=0.60: ("frac", rng.uniform(lo, hi))
    q_specs = []          # (qid, category, slot, question, answers, gold_tags, raw)
    taken = set()

    def _who(s: Slot) -> str:
        return rng.choice([w for w in _WHO if w not in s.exclude_who])

    def next_slot(ok=lambda s: True) -> Slot:
        for s in slots:
            if s.key not in taken and ok(s):
                taken.add(s.key)
                return s
        raise RuntimeError("ran out of slots")

    for j, cat in enumerate(list(cats) + ["recent", "unanswerable"]):
        qid = f"{cid}-q{j}"
        raw: Dict = {"subtype": cat}
        if cat in ("old", "paraphrase"):
            s = next_slot(); v, al = draw(s.pool)
            tag = f"{qid}:fact"
            ev(old_f(), *maybe_ack([fact(s.say[0].format(v=v), tag)]))
            q_specs.append((qid, cat, s, s.q if cat == "old" else s.pq, al, [tag], raw))
        elif cat == "distractor":
            s = next_slot(); v, al = draw(s.pool); dv, dal = draw(s.pool); who = _who(s)
            tag, dtag = f"{qid}:fact", f"{qid}:distractor"
            f0 = rng.uniform(0.03, 0.55)
            pair = [fact(s.say[0].format(v=v), tag), fact(s.other.format(who=who, v=dv), dtag)]
            rng.shuffle(pair)
            ev(("frac", f0), *maybe_ack(pair))
            raw.update(distractor_answers=dal, distractor_who=who)
            q_specs.append((qid, cat, s, s.q, al, [tag], raw))
        elif cat == "repeated":
            s = next_slot(); v, al = draw(s.pool)
            tags = [f"{qid}:fact{k}" for k in range(3)]
            texts = [s.say[0].format(v=v), s.say[0].format(v=v), s.say[1].format(v=v)]
            for k, (lo, hi) in enumerate([(0.03, 0.18), (0.22, 0.40), (0.44, 0.60)]):
                ev(old_f(lo, hi), *maybe_ack([fact(texts[k], tags[k])]))
            raw.update(mentions=["original", "exact_repeat", "reworded"])
            q_specs.append((qid, cat, s, s.q, al, tags, raw))
        elif cat == "correction":
            s = next_slot(); ov, oal = draw(s.pool); v, al = draw(s.pool)
            otag, tag = f"{qid}:superseded", f"{qid}:update"
            ev(old_f(0.03, 0.30), *maybe_ack([fact(s.say[0].format(v=ov), otag)]))
            ev(old_f(0.35, 0.60), *maybe_ack([fact(s.update.format(v=v), tag)]))
            raw.update(superseded_answers=oal, superseded_tag=otag)
            q_specs.append((qid, cat, s, s.q, al, [tag], raw))
        elif cat == "recent":
            s = next_slot(); v, al = draw(s.pool)
            tag = f"{qid}:fact"
            ev(("tail", rng.uniform(cfg["recent_tail_min"], cfg["recent_tail_max"])),
               *maybe_ack([fact(s.say[rng.randint(0, 1)].format(v=v), tag)]))
            q_specs.append((qid, cat, s, s.q, al, [tag], raw))
        else:  # unanswerable
            s = next_slot()
            if unans_kind == "near_miss":
                v, _ = draw(s.pool); who = _who(s)
                ev(("frac", rng.uniform(0.03, 0.97)), *maybe_ack([fact(s.say[0].format(v=v), f"{qid}:own_value")]))
                raw.update(subtype="near_miss", asked_about=who, own_value=v)
                q_specs.append((qid, cat, s, s.nq.format(who=who), [], [], raw))
            else:
                raw.update(subtype="absent")
                q_specs.append((qid, cat, s, s.q, [], [], raw))

    # ---- unasked irrelevant facts (attributes not asked about in this conversation)
    for k in range(cfg["n_irrelevant"]):
        s = next_slot()
        v, _ = draw(s.pool)
        text = s.say[0].format(v=v) if rng.random() < 0.5 else s.other.format(who=_who(s), v=v)
        ev(("frac", rng.uniform(0.03, 0.97)), *maybe_ack([fact(text, f"irrelevant:{s.key}")]))

    # ---- insert events into the filler by token position
    cum, acc = [], 0
    for m in filler:
        cum.append(acc)                  # tokens before filler[i]
        acc += count(m.role, m.text)
    at: Dict[int, List[_Event]] = {}
    for e in events:
        kind, x = e.pos
        tok = x * acc if kind == "frac" else acc - x
        idx = next((k for k, c in enumerate(cum) if c >= tok), len(filler))
        at.setdefault(idx, []).append(e)
    merged: List[_Msg] = []
    for k in range(len(filler) + 1):
        for e in sorted(at.get(k, []), key=lambda e: e.order):
            sess = filler[min(k, len(filler) - 1)].session
            for m in e.msgs:
                m.session = sess
                merged.append(m)
        if k < len(filler):
            merged.append(filler[k])

    # ---- external IDs, timestamps
    turns: List[Turn] = []
    tag_to_id: Dict[str, str] = {}
    minute: Dict[int, int] = {}
    for n, m in enumerate(merged):
        eid = f"{cid}-m{n:04d}"
        if m.fact:
            tag_to_id[m.fact] = eid
        day = m.session
        minute[day] = minute.get(day, 0) + 1
        month, dom = divmod(day, 28)
        ts = f"2026-{month + 1:02d}-{dom + 1:02d} {9 + (day * 5) % 11:02d}:{minute[day] % 60:02d}"
        turns.append(Turn(m.role, m.text, ts, eid, m.role))

    # ---- placement facts (exact token tails) and questions
    sizes = [count(t.role, t.text) for t in turns]
    tail_after = {}
    run = 0
    for t, n_tok in zip(reversed(turns), reversed(sizes)):
        run += n_tok
        tail_after[t.external_id] = run          # tokens from this message (inclusive) to the end
    n_total = sum(sizes)
    for qid, cat, s, qtext, answers, gold_tags, raw in q_specs:
        gold = [tag_to_id[t] for t in gold_tags]
        raw.update(slot=s.key, gold_tail_tokens=[tail_after[g] for g in gold])
        if "superseded_tag" in raw:
            raw["superseded_id"] = tag_to_id[raw.pop("superseded_tag")]
        questions.append(Question(qid, cid, qtext, list(dict.fromkeys(answers)), gold, bool(answers), cat, split,
                                  cat, None, raw))
    meta = {"conversation_id": cid, "split": split, "tokens": n_total, "messages": len(turns),
            "target_tokens": target}
    _check_conversation(turns, questions, sizes, cfg)
    return turns, questions, meta


def _check_conversation(turns: List[Turn], questions: List[Question], sizes: List[int], cfg: Dict) -> None:
    """Fail loudly if the construction does not hold. Never repairs anything."""
    ids = {t.external_id: k for k, t in enumerate(turns)}
    tail = {}
    run = 0
    for t, n in zip(reversed(turns), reversed(sizes)):
        run += n
        tail[t.external_id] = run
    total = sum(sizes)
    if not cfg["min_tokens"] <= total <= cfg["max_tokens"] + 2000:
        raise AssertionError(f"{turns[0].external_id}: {total} tokens outside range")
    for q in questions:
        if q.answerable:
            for g in q.gold_source_ids:
                if q.category == "recent" and tail[g] > cfg["recent_tail_limit"]:
                    raise AssertionError(f"{q.question_id}: recent fact {tail[g]} tokens from the end")
                if q.category != "recent" and tail[g] < cfg["old_tail_min"]:
                    raise AssertionError(f"{q.question_id}: old fact only {tail[g]} tokens from the end")
            for t in turns:
                hit = contains_answer(t.text, q.gold_answers)
                if hit and t.external_id not in q.gold_source_ids:
                    raise AssertionError(f"{q.question_id}: answer {q.gold_answers[0]!r} also in {t.external_id}")
                if not hit and t.external_id in q.gold_source_ids:
                    raise AssertionError(f"{q.question_id}: answer missing from gold {t.external_id}")
            if q.category == "correction" and ids[q.raw["superseded_id"]] >= ids[q.gold_source_ids[0]]:
                raise AssertionError(f"{q.question_id}: update precedes the superseded value")


DEFAULTS = dict(n_conversations=50, n_dev_conversations=10, min_tokens=9000, max_tokens=15000,
                n_irrelevant=8, ack_prob=0.5, recent_tail_min=250, recent_tail_max=1100,
                recent_tail_limit=1500, old_tail_min=3000, seed=0, max_attempts=25)


def generate_controlled(count: TokenCounter, tokenizer_id: str = "unknown", **overrides) -> Dataset:
    """Build the controlled benchmark. ``count(role, text)`` must return the tokens a message adds to
    the backend's cache (use ``ChatFormat.message_ids`` with the benchmark model's tokenizer)."""
    cfg = {**DEFAULTS, **overrides}
    if cfg["recent_tail_limit"] >= 2048 - 100 or cfg["old_tail_min"] <= 2048 + 500:
        raise ValueError("placement thresholds must keep recent facts resident and old facts evicted at C=2048")
    convs: Dict[str, Conversation] = {}
    questions: List[Question] = []
    metas = []
    for i in range(cfg["n_conversations"]):
        cats = [OLD_TYPES[(3 * i + j) % len(OLD_TYPES)] for j in range(3)]
        unans = "near_miss" if i % 2 == 0 else "absent"
        rejected = []
        for attempt in range(cfg["max_attempts"]):
            # Deterministic retry: a draw that breaks a check (e.g. one value's text containing another
            # question's answer) is discarded whole and redrawn from the next sub-seed; counts are recorded.
            rng = random.Random(f"{cfg['seed']}:{i}:{attempt}")
            try:
                turns, qs, meta = _make_conversation(i, cats, unans, rng, count, cfg)
                break
            except (AssertionError, RuntimeError) as e:
                rejected.append(str(e))
        else:
            raise RuntimeError(f"conversation {i}: no valid draw in {cfg['max_attempts']} attempts: {rejected[-3:]}")
        meta["rejected_draws"] = rejected
        convs[meta["conversation_id"]] = Conversation(meta["conversation_id"], turns, meta["split"])
        questions += qs
        metas.append(meta)
    toks = sorted(m["tokens"] for m in metas)
    source = {"generator": f"evaluation.controlled.generate_controlled ({GENERATOR_VERSION})",
              "config": cfg, "tokenizer": tokenizer_id,
              "token_stats": {"min": toks[0], "median": toks[len(toks) // 2], "max": toks[-1]},
              "rejected_draws": {m["conversation_id"]: m["rejected_draws"] for m in metas if m["rejected_draws"]},
              "note": "Synthetic planted-fact benchmark generated by Caleb (Heyi's set was not available). "
                      "Template filler; positions verified with the benchmark tokenizer."}
    return Dataset("controlled", convs, questions, is_fixture=False, source=source, schema_version=SCHEMA_VERSION)
