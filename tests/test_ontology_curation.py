import hashlib
import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

from scripts.curate_ontology import build_curated


ROOT = Path(__file__).resolve().parents[1]
OWL = "{http://www.w3.org/2002/07/owl#}"


def normalized(node):
    return (
        node.tag, tuple(sorted(node.attrib.items())), (node.text or "").strip(),
        tuple(normalized(child) for child in node)
    )


def operands(axiom):
    return [child for child in axiom if child.tag != OWL + "Annotation"]


class OntologyCurationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_path = ROOT / "data/raw/ontology/weapons.original.owx"
        cls.original = ET.parse(cls.original_path).getroot()
        cls.current = ET.parse(ROOT / "weapons.owx").getroot()
        cls.manifest = json.loads((ROOT / "data/manifests/ontology_curation.json").read_text())
        cls.old_ids = {item["old_iri"] for item in cls.manifest["replacements"]}
        cls.new_ids = {item["iri"] for item in cls.manifest["replacements"]}

    def test_original_is_preserved_and_output_is_reproducible(self):
        self.assertEqual(
            hashlib.sha256(self.original_path.read_bytes()).hexdigest(),
            "54fd81081bae833a2e6dcfe0bed50ba20e92de9cda67f7a607f9256994ae19c9"
        )
        self.assertEqual((ROOT / "weapons.owx").read_bytes(), build_curated())

    def test_schema_axioms_are_unchanged(self):
        instance_tags = {OWL + tag for tag in (
            "Declaration", "Annotation", "AnnotationAssertion", "ClassAssertion",
            "ObjectPropertyAssertion", "DataPropertyAssertion", "DifferentIndividuals"
        )}
        before = [normalized(a) for a in self.original if a.tag not in instance_tags]
        after = [normalized(a) for a in self.current if a.tag not in instance_tags]
        self.assertEqual(before, after)
        for kind in ["Class", "ObjectProperty", "DataProperty"]:
            before = {a[0].get("IRI") for a in self.original.findall(OWL + "Declaration") if a[0].tag == OWL + kind}
            after = {a[0].get("IRI") for a in self.current.findall(OWL + "Declaration") if a[0].tag == OWL + kind}
            self.assertEqual(before, after)

    def test_removed_ids_are_absent_and_all_local_references_are_declared(self):
        declarations = {
            (a[0].tag, a[0].get("IRI")) for a in self.current.findall(OWL + "Declaration")
        }
        for node in self.current.iter():
            self.assertNotIn(node.get("IRI"), self.old_ids)
            if node.tag in {OWL + name for name in ("Class", "ObjectProperty", "DataProperty", "NamedIndividual")}:
                iri = node.get("IRI", "")
                if iri.startswith("#"):
                    self.assertIn((node.tag, iri), declarations)
        unique = self.current.find(OWL + "DifferentIndividuals")
        ids = [node.get("IRI") for node in unique]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(self.new_ids.issubset(ids))

    def test_new_facts_have_provenance_and_no_demo_targets(self):
        seen = set()
        for axiom in self.current:
            if axiom.tag not in {OWL + name for name in (
                "ClassAssertion", "ObjectPropertyAssertion", "DataPropertyAssertion"
            )}:
                continue
            values = operands(axiom)
            if values[1].get("IRI") not in self.new_ids:
                continue
            seen.add(values[1].get("IRI"))
            source = axiom.find(OWL + "Annotation/" + OWL + "IRI")
            self.assertIsNotNone(source)
            self.assertTrue(source.text.startswith("https://"))
            for node in values:
                self.assertFalse(node.get("IRI", "").startswith("#Demo_"))
        self.assertEqual(seen, self.new_ids)

    def test_flags_dates_and_ammunition_are_not_blindly_inherited(self):
        data = {}
        for axiom in self.current.findall(OWL + "DataPropertyAssertion"):
            prop, subject, value = operands(axiom)
            key = (subject.get("IRI"), prop.get("IRI"))
            self.assertNotIn(key, data)
            data[key] = value.text
        for iri in self.new_ids:
            self.assertEqual(data[(iri, "#isIllustrative")], "false")
        self.assertNotIn(("#Colt_Model_1851_Navy", "#introductionYear"), data)
        self.assertNotIn(("#STEN_Mk_II", "#introductionYear"), data)
        self.assertEqual(data[("#Winchester_Model_1897", "#introductionYear")], "1897")
        self.assertEqual(data[("#Bren_Mk_I", "#introductionYear")], "1937")
        self.assertEqual(data[("#StG_44", "#introductionYear")], "1944")
        triples = {
            tuple(node.get("IRI") for node in operands(a))
            for a in self.current.findall(OWL + "ObjectPropertyAssertion")
        }
        self.assertIn(("#usesAmmunition", "#Colt_Model_1851_Navy", "#PercussionBall_36"), triples)
        self.assertNotIn(("#usesAmmunition", "#Colt_Model_1851_Navy", "#Cartridge_9x19"), triples)
        self.assertIn(("#hasActionType", "#STEN_Mk_II", "#Blowback"), triples)
        self.assertNotIn(("#hasActionType", "#STEN_Mk_II", "#GasOperated"), triples)

    def test_unrelated_assertions_and_demo_flags_are_preserved(self):
        tags = {OWL + name for name in (
            "ClassAssertion", "ObjectPropertyAssertion", "DataPropertyAssertion", "AnnotationAssertion"
        )}
        current_axioms = {normalized(a) for a in self.current}
        for axiom in self.original:
            if axiom.tag in tags and not any(node.get("IRI") in self.old_ids for node in axiom):
                self.assertIn(normalized(axiom), current_axioms)
        illustrative = [
            operands(a)[1].get("IRI")
            for a in self.current.findall(OWL + "DataPropertyAssertion")
            if operands(a)[0].get("IRI") == "#isIllustrative" and operands(a)[2].text == "true"
        ]
        self.assertEqual(len(illustrative), 7)


if __name__ == "__main__":
    unittest.main()
