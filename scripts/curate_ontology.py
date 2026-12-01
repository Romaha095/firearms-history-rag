import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
OWL = "{http://www.w3.org/2002/07/owl#}"
XSD = "http://www.w3.org/2001/XMLSchema#"
SOURCE = ROOT / "data/raw/ontology/weapons.original.owx"
MANIFEST = ROOT / "data/manifests/ontology_curation.json"


def element(tag, **attributes):
    return ET.Element(OWL + tag, attributes)


def reference(tag, iri):
    return element(tag, IRI=iri)


def literal(value, datatype=None):
    node = element("Literal", **({"datatypeIRI": XSD + datatype} if datatype else {}))
    node.text = str(value)
    return node


def sourced_axiom(tag, source, *children):
    node = element(tag)
    annotation = element("Annotation")
    annotation.append(element("AnnotationProperty", abbreviatedIRI="rdfs:seeAlso"))
    source_node = element("IRI")
    source_node.text = source
    annotation.append(source_node)
    node.append(annotation)
    node.extend(children)
    return node


def annotation_assertion(property_name, iri, value, is_iri=False):
    node = element("AnnotationAssertion")
    node.append(element("AnnotationProperty", abbreviatedIRI=property_name))
    subject = element("IRI")
    subject.text = iri
    node.append(subject)
    target = element("IRI") if is_iri else literal(value)
    target.text = value
    node.append(target)
    return node


def build_curated():
    manifest = json.loads(MANIFEST.read_text())
    original = SOURCE.read_bytes()
    root = ET.fromstring(original)
    replacements = {item["old_iri"]: item["iri"] for item in manifest["replacements"]}
    assertion_tags = {OWL + name for name in (
        "ClassAssertion", "ObjectPropertyAssertion", "DataPropertyAssertion"
    )}
    for axiom in list(root):
        if axiom.tag in assertion_tags:
            individuals = axiom.findall(OWL + "NamedIndividual")
            if individuals and individuals[0].get("IRI") in replacements:
                root.remove(axiom)
                continue
        for node in axiom.iter():
            if node.get("IRI") in replacements:
                node.set("IRI", replacements[node.get("IRI")])
            if node.tag == OWL + "IRI" and node.text in replacements:
                node.text = replacements[node.text]
    version = root.find(OWL + "Annotation/" + OWL + "Literal")
    version.text = "1.1 - 2026-11-11 - sourced historical firearm examples"
    sources = manifest["sources"]
    for concept in manifest["concepts"]:
        declaration = element("Declaration")
        declaration.append(reference("NamedIndividual", concept["iri"]))
        root.append(declaration)
        source = sources[concept["source"]]
        root.append(sourced_axiom(
            "ClassAssertion", source,
            reference("Class", concept["class"]), reference("NamedIndividual", concept["iri"])
        ))
        root.append(annotation_assertion("rdfs:label", concept["iri"], concept["label"]))
        root.append(annotation_assertion("rdfs:seeAlso", concept["iri"], source, True))
        if "caliber" in concept:
            root.append(sourced_axiom(
                "DataPropertyAssertion", source,
                reference("DataProperty", "#caliberDesignation"),
                reference("NamedIndividual", concept["iri"]), literal(concept["caliber"], "string")
            ))
    for item in manifest["replacements"]:
        iri = item["iri"]
        source = sources[item["sources"][0]]
        root.append(sourced_axiom(
            "ClassAssertion", source,
            reference("Class", item["class"]), reference("NamedIndividual", iri)
        ))
        root.append(sourced_axiom(
            "DataPropertyAssertion", source,
            reference("DataProperty", "#isIllustrative"),
            reference("NamedIndividual", iri), literal("false", "boolean")
        ))
        if "introduction_year" in item:
            root.append(sourced_axiom(
                "DataPropertyAssertion", sources[item["year_source"]],
                reference("DataProperty", "#introductionYear"),
                reference("NamedIndividual", iri), literal(item["introduction_year"], "integer")
            ))
        for relation in item["relations"]:
            root.append(sourced_axiom(
                "ObjectPropertyAssertion", sources[relation["source"]],
                reference("ObjectProperty", relation["property"]),
                reference("NamedIndividual", iri), reference("NamedIndividual", relation["target"])
            ))
        root.append(annotation_assertion("rdfs:label", iri, item["label"]))
        root.append(annotation_assertion("rdfs:comment", iri, item["note"]))
        for source_id in item["sources"]:
            root.append(annotation_assertion("rdfs:seeAlso", iri, sources[source_id], True))
    ET.register_namespace("", OWL[1:-1])
    ET.indent(root, space="    ")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    result = build_curated()
    target = ROOT / "weapons.owx"
    if arguments.check:
        if target.read_bytes() != result:
            raise SystemExit("Working ontology differs from the reproducible curation output")
        print("Working ontology matches the curation manifest")
    else:
        target.write_bytes(result)
        print("Updated weapons.owx; archived original preserved")


if __name__ == "__main__":
    main()
