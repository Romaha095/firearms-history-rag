from collections import defaultdict, deque
import hashlib
from pathlib import Path
import re
from urllib.parse import urljoin
import xml.etree.ElementTree as ET


OWL = "{http://www.w3.org/2002/07/owl#}"
ALIASES = {
    "WeaponModel": ("weapon", "weapons"),
    "FirearmModel": ("firearm", "firearms"),
    "HandgunModel": ("handgun", "handguns"),
    "LongGunModel": ("long gun", "long guns"),
    "AutomaticFirearmModel": ("automatic firearm", "automatic firearms"),
    "SemiautomaticFirearmModel": ("semiautomatic firearm", "semiautomatic firearms", "semi automatic firearm", "semi automatic firearms"),
    "RifleModel": ("rifle", "rifles"),
    "PistolModel": ("pistol", "pistols"),
    "RevolverModel": ("revolver", "revolvers"),
    "ShotgunModel": ("shotgun", "shotguns"),
    "MachineGunModel": ("machine gun", "machine guns"),
    "SubmachineGunModel": ("submachine gun", "submachine guns"),
}


def expand(path, query, max_terms=12, max_depth=2):
    raw = Path(path).read_bytes()
    root = ET.fromstring(raw)
    if root.tag != OWL + "Ontology":
        raise ValueError("Expected an OWL/XML ontology")
    if root.find(OWL + "Import") is not None:
        raise ValueError("Ontology imports are not supported")
    base = root.get("{http://www.w3.org/XML/1998/namespace}base") or root.get("ontologyIRI")
    if not base:
        raise ValueError("Ontology base IRI is missing")
    def iri(value):
        return urljoin(base, value)
    def local(value):
        return value.rsplit("#", 1)[-1]
    classes = set()
    descendants = defaultdict(set)
    instances = defaultdict(set)
    illustrative = {}
    labels = {}
    declared_individuals = set()
    object_edges = []
    for declaration in root.findall(OWL + "Declaration"):
        for child in declaration:
            if child.tag == OWL + "Class" and child.get("IRI"):
                classes.add(iri(child.get("IRI")))
            elif child.tag == OWL + "NamedIndividual" and child.get("IRI"):
                declared_individuals.add(iri(child.get("IRI")))
    for axiom in root.findall(OWL + "SubClassOf"):
        parts = [child for child in axiom if child.tag != OWL + "Annotation"]
        if len(parts) == 2 and all(child.tag == OWL + "Class" and child.get("IRI") for child in parts):
            descendants[iri(parts[1].get("IRI"))].add(iri(parts[0].get("IRI")))
    for axiom in root.findall(OWL + "ClassAssertion"):
        parts = [child for child in axiom if child.tag != OWL + "Annotation"]
        if len(parts) == 2 and parts[0].tag == OWL + "Class" and parts[1].tag == OWL + "NamedIndividual" and parts[0].get("IRI") and parts[1].get("IRI"):
            instances[iri(parts[0].get("IRI"))].add(iri(parts[1].get("IRI")))
    for axiom in root.findall(OWL + "DataPropertyAssertion"):
        parts = [child for child in axiom if child.tag != OWL + "Annotation"]
        if len(parts) == 3 and parts[0].tag == OWL + "DataProperty" and parts[0].get("IRI") == "#isIllustrative" and parts[1].tag == OWL + "NamedIndividual" and parts[1].get("IRI") and parts[2].tag == OWL + "Literal":
            illustrative[iri(parts[1].get("IRI"))] = (parts[2].text or "").strip().lower()
    for axiom in root.findall(OWL + "AnnotationAssertion"):
        parts = [child for child in axiom if child.tag != OWL + "Annotation"]
        if len(parts) == 3 and parts[0].get("abbreviatedIRI") == "rdfs:label" and parts[1].tag == OWL + "IRI" and parts[1].text and parts[2].tag == OWL + "Literal" and parts[2].text:
            labels[iri(parts[1].text)] = parts[2].text.strip()
    for axiom in root.findall(OWL + "ObjectPropertyAssertion"):
        parts = [child for child in axiom if child.tag != OWL + "Annotation"]
        if len(parts) == 3 and parts[0].tag == OWL + "ObjectProperty" and all(child.tag == OWL + "NamedIndividual" for child in parts[1:]) and all(child.get("IRI") for child in parts):
            subject, predicate, target = iri(parts[1].get("IRI")), iri(parts[0].get("IRI")), iri(parts[2].get("IRI"))
            if any(local(node).startswith("Demo_") or illustrative.get(node) == "true" for node in (subject, target)):
                continue
            object_edges.append({"subject": subject, "predicate": predicate, "object": target})
    normalized = re.sub(r"[^\w]+", " ", query.casefold()).strip()
    safe_individuals = {node for node in declared_individuals if not local(node).startswith("Demo_") and illustrative.get(node) != "true"}
    individual_aliases = {}
    curated_aliases = {
        "GLOCK_17": ("glock 17", "g17"), "GLOCK_19": ("glock 19", "g19"),
        "Beretta_92FS": ("beretta 92fs", "92fs"), "CZ_75_B": ("cz 75 b",),
        "CZ_P10_C": ("cz p10 c",), "StG_44": ("stg 44", "stg44", "sturmgewehr 44"),
        "STEN_Mk_II": ("sten mk ii", "sten mark ii"), "Bren_Mk_I": ("bren mk i", "bren mark i"),
        "Cartridge_9x19": ("9x19", "9 x 19"), "Cartridge_303British": ("303 british",),
        "Cartridge_792x33Kurz": ("7 92 x 33 kurz", "7 92x33 kurz"),
        "CeskaZbrojovka": ("ceska zbrojovka",),
    }
    for node in sorted(safe_individuals):
        name = local(node)
        candidates = list(curated_aliases.get(name, ()))
        if node in labels:
            candidates.append(labels[node])
        candidates.append(name.replace("_", " "))
        for candidate in candidates:
            alias = re.sub(r"[^\w]+", " ", candidate.casefold()).strip()
            if len(alias) >= 4 or (len(alias) >= 3 and candidate in curated_aliases.get(name, ())):
                individual_aliases.setdefault(alias, set()).add(node)
    individual_matches = []
    occupied = []
    for alias in sorted(individual_aliases, key=lambda value: (-len(value), value)):
        if len(individual_aliases[alias]) != 1:
            continue
        node = next(iter(individual_aliases[alias]))
        for occurrence in re.finditer(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", normalized):
            start, end = occurrence.span()
            if any(start < other_end and end > other_start for other_start, other_end in occupied):
                continue
            occupied.append((start, end))
            individual_matches.append({"iri": node, "matched": alias, "kind": "individual"})
    matches = []
    for name, aliases in ALIASES.items():
        concept = iri("#" + name)
        if concept not in classes:
            continue
        for alias in aliases:
            if re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", normalized):
                matches.append({"iri": concept, "matched": alias, "kind": "class"})
                break
    matches.extend(individual_matches)
    qualifiers = ("bolt action", "self loading", "semi automatic", "semiautomatic", "fully automatic", "automatic", "lever action", "pump action", "single shot")
    for match in matches:
        if match["kind"] == "class" and any(re.search(r"(?<!\w)" + re.escape(qualifier) + r"\s+" + re.escape(match["matched"]) + r"(?!\w)", normalized) for qualifier in qualifiers):
            match["expansion_suppressed"] = "The ontology does not establish that class members match the query's qualifier"
    terms = []
    seen = set()
    for match in matches:
        if match["kind"] != "class" or "expansion_suppressed" in match or individual_matches:
            continue
        queue = deque([(match["iri"], [], 0)])
        visited = set()
        while queue and len(terms) < max_terms:
            current, path_edges, depth = queue.popleft()
            if current in visited:
                continue
            visited.add(current)
            if depth:
                name = local(current)
                if name in ALIASES:
                    term = ALIASES[name][0]
                    if term not in seen and not re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", normalized):
                        terms.append({"term": term, "iri": current, "path": path_edges})
                        seen.add(term)
            for individual in sorted(instances[current]):
                if illustrative.get(individual) != "false" or local(individual).startswith("Demo_"):
                    continue
                term = labels.get(individual, local(individual).replace("_", " "))
                short_name = re.search(r"\(([^()]+)\)\s*$", term)
                if short_name:
                    term = short_name.group(1)
                if term.casefold() not in seen and term.casefold() not in normalized and len(terms) < max_terms:
                    edge = {"subject": individual, "predicate": "http://www.w3.org/1999/02/22-rdf-syntax-ns#type", "object": current}
                    terms.append({"term": term, "iri": individual, "path": path_edges + [edge]})
                    seen.add(term.casefold())
            if depth < max_depth:
                for child in sorted(descendants[current]):
                    edge = {"subject": child, "predicate": "http://www.w3.org/2000/01/rdf-schema#subClassOf", "object": current}
                    queue.append((child, path_edges + [edge], depth + 1))
    anchors = []
    aliases = []
    for match in individual_matches:
        for alias, nodes in sorted(individual_aliases.items()):
            if nodes != {match["iri"]} or len(aliases) >= max_terms:
                continue
            if alias not in anchors:
                anchors.append(alias)
            if alias != match["matched"] and alias not in aliases:
                aliases.append(alias)
    adjacency = defaultdict(list)
    for edge in object_edges:
        adjacency[edge["subject"]].append((edge["object"], edge))
        adjacency[edge["object"]].append((edge["subject"], edge))
    for match in individual_matches:
        origin = match["iri"]
        queue = deque([(origin, [], 0)])
        visited = {origin}
        while queue and len(terms) < max_terms:
            current, path_edges, depth = queue.popleft()
            if depth >= max_depth:
                continue
            for target, edge in sorted(adjacency[current], key=lambda item: (item[1]["predicate"], item[0])):
                if target in visited or target not in safe_individuals:
                    continue
                if depth and not (path_edges[-1]["predicate"].endswith("#manufacturedBy") and edge["predicate"].endswith("#manufacturerBasedIn") and path_edges[-1]["subject"] == origin and edge["subject"] == current):
                    continue
                visited.add(target)
                new_path = path_edges + [edge]
                term = labels.get(target, (curated_aliases.get(local(target)) or (local(target).replace("_", " "),))[0])
                short_name = re.search(r"\(([^()]+)\)\s*$", term)
                if short_name:
                    term = short_name.group(1)
                norm_term = re.sub(r"[^\w]+", " ", term.casefold()).strip()
                if norm_term not in seen and norm_term not in normalized and len(terms) < max_terms:
                    terms.append({"term": term, "iri": target, "path": new_path})
                    seen.add(norm_term)
                if depth + 1 < max_depth:
                    queue.append((target, new_path, depth + 1))
    return {"sha256": hashlib.sha256(raw).hexdigest(), "matches": matches, "expansions": terms, "anchors": anchors, "aliases": aliases, "max_depth": max_depth}
