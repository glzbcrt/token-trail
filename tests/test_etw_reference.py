"""Verify the standalone ETW reference against production instrumentation."""

from html.parser import HTMLParser
import json
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "src" / "inference"
WRITERS = r"LOAD_EVENT|GENERATION_EVENT|TOKEN_EVENT|HEAD_EVENT|CACHE_EVENT|DECISION_EVENT"
TYPES = {
    "String": "string", "Utf8String": "UTF-8 string", "Bool": "bool",
    "Int32": "int32", "UInt32": "uint32", "Int64": "int64", "UInt64": "uint64",
    "Float32": "float32", "Float64": "float64", "Binary": "binary",
}


def call_end(source, start):
    """Find a C call's closing parenthesis without counting quoted contents."""
    depth = 0
    quoted = False
    escaped = False
    for index in range(source.index("(", start), len(source)):
        char = source[index]
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index + 1
    raise ValueError(f"Unclosed call at {start}")


def functions(source):
    return list(re.finditer(
        r'^(?:extern\s+"C"\s+)?(?:static\s+)?(?:inline\s+)?[\w*]+\s+(\w+)\s*\([^;{}]*\)\s*\{',
        source, re.MULTILINE,
    ))


def owner_at(definitions, position):
    return next(match.group(1) for match in reversed(definitions) if match.start() < position)


def event_schemas():
    source = (ENGINE / "etw.c").read_text(encoding="utf-8-sig")
    definitions = functions(source)
    pattern = rf'\b(?:{WRITERS})\(\s*"(\w+)"|TraceLoggingWriteActivity\(\s*engine_provider,\s*"(\w+)"'
    events = {}
    for match in re.finditer(pattern, source):
        name = match.group(1) or match.group(2)
        end = call_end(source, match.start())
        body = source[match.start():end]
        fields = []
        for field in re.finditer(r"\bTraceLogging(" + "|".join(TYPES) + r")\(", body):
            field_end = call_end(body, field.start())
            text = body[field.start():field_end]
            property_name = re.search(r'"(\w+)"\s*\)$', text).group(1)
            fields.append({
                "name": property_name, "type": TYPES[field.group(1)],
                "line": source.count("\n", 0, match.start() + field.start()) + 1,
            })
        events[name] = {
            "writer": owner_at(definitions, match.start()),
            "line": source.count("\n", 0, match.start()) + 1,
            "end": source.count("\n", 0, end) + 1,
            "fields": fields,
        }
    return events


def emission_sites(events):
    writers = {event["writer"] for event in events.values()}
    sites = {writer: [] for writer in writers}
    for path in sorted(ENGINE.iterdir()):
        if path.suffix not in (".c", ".cu", ".h") or path.name in ("etw.c", "etw.h"):
            continue
        source = path.read_text(encoding="utf-8-sig")
        definitions = functions(source)
        for match in re.finditer(r"\b(engine_etw_\w+)\s*\(", source):
            writer = match.group(1)
            if writer not in writers:
                continue
            end = call_end(source, match.start())
            line = source.count("\n", 0, match.start()) + 1
            sites[writer].append({
                "path": path.relative_to(ROOT).as_posix(), "line": line,
                "end": source.count("\n", 0, end) + 1,
                "function": owner_at(definitions, match.start()),
            })
    return sites


class ReferenceParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.events = {}
        self.current = None
        self.ids = []
        self.source_links = []
        self.scripts = {}
        self.script = None
        self.external_assets = []
        self.fragments = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if tag == "article" and "data-event" in attrs:
            self.current = {"writer": attrs["data-writer"], "fields": [], "sites": []}
            self.events[attrs["data-event"]] = self.current
        if tag == "tr" and "data-property" in attrs:
            self.current["fields"].append((attrs["data-property"], attrs["data-type"]))
        if "data-emitter" in attrs:
            self.current["sites"].append((attrs["data-source"], int(attrs["data-line"])))
        if "data-source" in attrs:
            self.source_links.append((attrs["data-source"], int(attrs["data-line"])))
        if tag == "script":
            self.script = attrs.get("id")
            if self.script:
                self.scripts[self.script] = ""
        if tag in ("script", "link", "img") and ("src" in attrs or "href" in attrs):
            self.external_assets.append(attrs.get("src", attrs.get("href")))
        if tag == "a" and attrs.get("href", "").startswith("#"):
            self.fragments.append(attrs["href"][1:])

    def handle_endtag(self, tag):
        if tag == "article":
            self.current = None
        if tag == "script":
            self.script = None

    def handle_data(self, data):
        if self.script:
            self.scripts[self.script] += data


class EtwReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = ReferenceParser()
        cls.page.feed((ROOT / "etw.html").read_text(encoding="utf-8"))
        cls.schemas = event_schemas()

    def test_every_event_and_typed_property_is_documented(self):
        self.assertEqual(self.page.events.keys(), self.schemas.keys())
        for name, schema in self.schemas.items():
            with self.subTest(event=name):
                entry = self.page.events[name]
                self.assertEqual(entry["writer"], schema["writer"])
                self.assertEqual(entry["fields"], [(field["name"], field["type"]) for field in schema["fields"]])

    def test_all_direct_production_emission_sites_are_listed(self):
        sites = emission_sites(self.schemas)
        for name, schema in self.schemas.items():
            with self.subTest(event=name):
                expected = {(site["path"], site["line"]) for site in sites[schema["writer"]]}
                self.assertTrue(expected)
                self.assertEqual(set(self.page.events[name]["sites"]), expected)

    def test_navigation_and_embedded_source_are_self_contained(self):
        self.assertEqual(len(self.page.ids), len(set(self.page.ids)), "Duplicate HTML IDs")
        self.assertFalse(self.page.external_assets, "Page must not require external assets")
        ids = set(self.page.ids)
        for fragment in self.page.fragments:
            self.assertIn(fragment, ids)
        sources = json.loads(self.page.scripts["source-data"])
        for path, line in self.page.source_links:
            with self.subTest(path=path, line=line):
                actual = (ROOT / path).read_text(encoding="utf-8-sig").splitlines()
                self.assertTrue(1 <= line <= len(actual))
                self.assertEqual(sources[path][line - 1], actual[line - 1])


if __name__ == "__main__":
    unittest.main()
