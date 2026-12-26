"""Two questions of the draft on real words: which entity of another world has an object's purpose, and which world does
a text prompt ask for?

Attention-free throughout: ConceptNet Numberbatch word vectors (a lookup table) and ConceptNet's crowd-written UsedFor
and CapableOf statements. The accepted answers below were written before the first run.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import zipfile
from pathlib import Path

import numpy as np

URLS = """data (both CC BY-SA 4.0), put both files in one folder:
  https://conceptnet.s3.amazonaws.com/downloads/2019/numberbatch/numberbatch-en-19.08.txt.gz
  https://s3.amazonaws.com/conceptnet/downloads/2019/edges/conceptnet-assertions-5.7.0.csv.gz"""

MEDIEVAL = """carriage cart horse torch lantern candle cottage castle tower church tavern stable cellar well barrel
chest basket throne stool bench sword shield armor bow crossbow scroll quill market bridge windmill cauldron fireplace
plough knight guard messenger tapestry bell gate banner map compass sundial ship saddle""".split()
FOREST = """tree log tree_stump rock boulder cave den nest burrow bear deer wolf squirrel bird owl firefly moon river
stream waterfall pond moss mushroom fern bush leaf berry branch stick vine trail path spider_web flower acorn mud
grass""".split()

ANSWERS = {
    "medieval": (MEDIEVAL, {
        "car": "carriage cart horse", "bus": "carriage cart", "truck": "cart carriage", "bicycle": "horse cart",
        "motorcycle": "horse", "street_lamp": "torch lantern candle", "flashlight": "torch lantern candle",
        "light_bulb": "candle torch lantern", "apartment": "cottage", "skyscraper": "tower castle",
        "garage": "stable", "trash_can": "barrel basket", "refrigerator": "cellar", "microwave": "fireplace cauldron",
        "radiator": "fireplace", "chair": "stool throne bench", "sofa": "bench throne stool",
        "rifle": "bow crossbow sword", "pen": "quill", "book": "scroll", "telephone": "messenger bell",
        "clock": "sundial bell", "faucet": "well", "supermarket": "market", "restaurant": "tavern",
        "billboard": "banner", "tractor": "plough horse", "police_officer": "guard knight",
        "suitcase": "chest basket"}),
    "forest": (FOREST, {
        "house": "cave den nest burrow", "apartment": "nest cave den burrow", "chair": "log tree_stump rock",
        "bench": "log tree_stump rock", "bed": "moss leaf nest grass", "street_lamp": "firefly moon",
        "flashlight": "firefly moon", "faucet": "stream river waterfall", "shower": "waterfall",
        "swimming_pool": "pond river", "road": "trail path", "umbrella": "tree leaf", "rope": "vine",
        "carpet": "grass moss", "sandwich": "berry mushroom acorn", "fence": "bush"}),
}
WORLDS = {                                  # a world is the list of its entities; prompts avoid naming them
    "medieval village": MEDIEVAL[:18],
    "forest": FOREST[:18],
    "modern city": "car bus skyscraper street_lamp traffic_light supermarket taxi subway sidewalk office".split(),
    "beach": "sand wave seashell surfboard umbrella crab towel palm_tree lifeguard boat".split(),
    "farm": "barn cow chicken tractor hay pig fence field sheep farmer".split(),
    "desert": "dune cactus camel scorpion oasis lizard sand rattlesnake nomad tent".split(),
    "sea floor": "coral fish shark seaweed octopus shipwreck whale jellyfish submarine starfish".split(),
    "space station": "astronaut rocket satellite robot airlock spacesuit laser planet telescope antenna".split(),
}
PROMPTS = {
    "medieval village": ("knights and peasants", "life in the feudal age", "a fairy tale kingdom"),
    "forest": ("deep in the woods", "wild nature with old oaks", "a walk in the wilderness"),
    "modern city": ("downtown at rush hour", "a busy metropolis", "streets full of traffic"),
    "beach": ("a summer holiday by the sea", "sunbathing on the coast", "tropical island vacation"),
    "farm": ("rural countryside life", "growing crops and raising animals", "an agricultural village"),
    "desert": ("hot dry wasteland", "the sahara", "arid land without water"),
    "sea floor": ("deep under the ocean", "scuba diving on a reef", "underwater life"),
    "space station": ("science fiction future", "orbiting above the earth", "life in zero gravity"),
}
# Image prompts: a COCO label that gives the scene away -> the world. Tested with that label hidden and shown.
SCENES = {"traffic light": "modern city", "parking meter": "modern city", "surfboard": "beach", "cow": "farm",
          "sheep": "farm"}
STOP = set("a an the of to in on at for with from and or your you it its up one some something someone out into by be "
           "is are as that this things thing people person place get getting go going use using used make making have "
           "having".split())


def words(phrase: str) -> list[str]:
    return [w for w in phrase.split("_") if w not in STOP]


def read_purposes(path: Path, names: set[str], cache: Path) -> dict[str, list[str]]:
    """What ConceptNet says each name is used for or can do, as underscored phrases."""
    if not cache.exists():
        keep = re.compile(r"\t/r/(UsedFor|CapableOf)\t/c/en/([^/\t]+)[^\t]*\t/c/en/([^/\t]+)")
        with gzip.open(path, "rt", encoding="utf8") as f, open(cache, "w", encoding="utf8") as out:
            for line in f:
                if m := keep.search(line):
                    out.write("\t".join(m.groups()) + "\n")
    said: dict[str, list[str]] = {n: [] for n in names}
    for line in cache.read_text(encoding="utf8").splitlines():
        _, start, end = line.split("\t")
        if start in said:
            said[start].append(end)
    return said


def read_vectors(path: Path, names: set[str]) -> dict[str, np.ndarray]:
    found = {}
    with gzip.open(path, "rt", encoding="utf8") as f:
        next(f)
        for line in f:
            name, _, rest = line.partition(" ")
            if name in names:
                v = np.array(rest.split(), np.float32)
                found[name] = v / np.linalg.norm(v)
    return found


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def embed(names: list[str], mix: float, vectors: dict[str, np.ndarray], said: dict[str, list[str]]) -> np.ndarray:
    """(1 - mix) of the name's direction plus mix of the direction of what it is for, as unit vectors (N, 300)."""
    out = []
    for n in names:
        parts = [vectors[w] for w in ([n] if n in vectors else words(n)) if w in vectors]
        name = unit(np.mean(parts, 0))
        uses = [vectors[w] for phrase in said[n] for w in words(phrase) if w in vectors and w != n]
        use = unit(np.mean(uses, 0)) if uses else name
        out.append(unit((1 - mix) * name + mix * use))
    return np.stack(out)


def score(ranked: list[list[str]], accepted: list[set[str]]) -> np.ndarray:
    """(queries, 3): right at 1, right within 3, 1 / rank of the first right answer."""
    first = [next(i for i, r in enumerate(names) if r in ok) for names, ok in zip(ranked, accepted)]
    return np.array([[i < 1, i < 3, 1 / (i + 1)] for i in first], float)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, epilog=URLS, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path, help="folder with the two downloaded files")
    p.add_argument("--show", action="store_true", help="print the three best answers of every query. Default: off")
    p.add_argument("--coco", type=Path, metavar="ZIP", help="also test pictures as prompts, with the labels of "
                   "annotations_trainval2017.zip (address: scripts/silhouettes.py --help). Default: off")
    a = p.parse_args()
    names = {n for bank, answers in ANSWERS.values() for n in (*bank, *answers)} | {
        n for world in WORLDS.values() for n in world}
    said = read_purposes(a.folder / "conceptnet-assertions-5.7.0.csv.gz", names, a.folder / "purposes.tsv")
    wanted = names | {w for prompts in PROMPTS.values() for text in prompts for w in text.split()}
    wanted |= {w for n in names for w in words(n)} | {w for ps in said.values() for q in ps for w in words(q)}
    pictures = read_pictures(a.coco) if a.coco else []
    wanted |= {w for _, telling, others in pictures for n in telling + others for w in (n, *words(n))}
    vectors = read_vectors(a.folder / "numberbatch-en-19.08.txt.gz", wanted)
    silent = sorted(n for n in names if not said[n])
    print(f"{len(names)} names, {sum(map(len, said.values()))} statements; none for: {' '.join(silent) or '-'}")

    print(f"{'key':34}{'world':10}{'top 1':>7}{'top 3':>7}{'1/rank':>8}   95% interval of top 3")
    rng = np.random.default_rng(0)
    for mix, label in ((0.0, "name"), (1.0, "purpose"), (0.5, "half name, half purpose")):
        for centred in (False, True):
            both = []
            for world, (bank, answers) in ANSWERS.items():
                q, keys = embed(list(answers), mix, vectors, said), embed(bank, mix, vectors, said)
                if centred:                                                 # take away what a world's names share
                    q, keys = unit(q - q.mean(0)), unit(keys - keys.mean(0))
                order = (-(q @ keys.T)).argsort(1)
                ranked = [[bank[i] for i in row] for row in order]
                s = score(ranked, [set(v.split()) for v in answers.values()])
                both.append(s)
                if a.show:
                    for (query, ok), r in zip(answers.items(), ranked):
                        print(f"    {query:16}{' '.join(r[:3]):40}{'' if r[0] in ok.split() else 'wanted ' + ok}")
                _print(label + (", centred" if centred else ""), world, s, rng)
            _print(label + (", centred" if centred else ""), "both", np.concatenate(both), rng)


    prompt_test(vectors, a.show)
    if a.coco:
        image_prompt_test(vectors, pictures)


def world_keys(vectors: dict[str, np.ndarray]) -> np.ndarray:
    """One unit vector per world: the mean of its names, minus what all worlds share."""
    keys = np.stack([unit(np.mean([vectors[w] for n in names for w in ([n] if n in vectors else words(n))
                                   if w in vectors], 0)) for names in WORLDS.values()])
    return unit(keys - keys.mean(0))


def read_pictures(archive: Path) -> list[tuple[str, list[str], list[str]]]:
    """(world, telling names, names of the other objects) of the COCO val2017 pictures that point to one world and show
    something else too. The labels stand for a segmenter that names what it sees. People are left out."""
    with zipfile.ZipFile(archive) as z:
        data = json.loads(z.read("annotations/instances_val2017.json"))
    names = {c["id"]: c["name"] for c in data["categories"]}
    seen: dict[int, set[str]] = {}
    for a in data["annotations"]:
        seen.setdefault(a["image_id"], set()).add(names[a["category_id"]])
    out = []
    for labels in seen.values():
        world = {SCENES[n] for n in labels if n in SCENES}
        others = sorted(n.replace(" ", "_") for n in labels if n not in SCENES and n != "person")
        if len(world) == 1 and others:
            out.append((world.pop(), [n.replace(" ", "_") for n in labels if n in SCENES], others))
    return out


def image_prompt_test(vectors: dict[str, np.ndarray], pictures: list[tuple[str, list[str], list[str]]]) -> None:
    """The same search with a picture as the prompt: the mean vector of the names of its objects."""
    keys, order = world_keys(vectors), list(WORLDS)
    for shown in (False, True):
        right: dict[str, list[bool]] = {}
        for world, telling, others in pictures:
            names = telling + others if shown else others
            q = np.mean([vectors[w] for n in names for w in ([n] if n in vectors else words(n)) if w in vectors], 0)
            right.setdefault(world, []).append(order[int((keys @ q).argmax())] == world)
        print(f"picture to world, telling label {'shown' if shown else 'hidden'}: "
              + ", ".join(f"{w} {np.mean(r):.0%} of {len(r)}" for w, r in right.items())
              + f"; mean {np.mean([np.mean(r) for r in right.values()]):.0%}")


def prompt_test(vectors: dict[str, np.ndarray], show: bool) -> None:
    """Find the world a prompt asks for: the mean vector of its words against the mean of each world's names."""
    keys = world_keys(vectors)
    right = 0
    for i, prompts in enumerate(PROMPTS.values()):
        for text in prompts:
            q = unit(np.mean([vectors[w] for w in text.split() if w in vectors and w not in STOP], 0))
            best = int((keys @ q).argmax())
            right += best == i
            if show or best != i:
                print(f"    '{text}' -> {list(WORLDS)[best]}{'' if best == i else ', wanted ' + list(WORLDS)[i]}")
    print(f"prompt to world: {right} of {sum(map(len, PROMPTS.values()))} right, among {len(WORLDS)} worlds")


def _print(label: str, world: str, s: np.ndarray, rng: np.random.Generator) -> None:
    draws = s[rng.integers(0, len(s), (2000, len(s))), 1].mean(1)
    low, high = np.percentile(draws, [2.5, 97.5])
    top1, top3, rank = s.mean(0)
    print(f"{label:34}{world:10}{top1:7.2f}{top3:7.2f}{rank:8.2f}   {low:.2f} to {high:.2f} ({len(s)} queries)")


if __name__ == "__main__":
    main()
