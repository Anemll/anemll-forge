"""Checks for the nested specialization records in MPSGraph manifests."""
import json
from pathlib import Path
import plistlib
import tempfile
import unittest

from verify_ane_manifest import verify_manifest


class PlacementChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "manifest.plist"

    def write(self, arch="h19p", mode=2, omit=False, duplicate=False, gpu=False, extra=None):
        symbols, attrs = {}, {}
        for i in range(2):
            key = json.dumps({
                "entryFunctionName": f"fn{0 if duplicate else i}",
                "deviceDescriptor": [0, 7 + i, arch],
                "compilationDescriptor": {} if omit and i else {"aneBondedCompileMode": mode},
            })
            symbol = f"symbol{i}"
            symbols[key] = symbol
            attrs[symbol] = ["mps.fullyPlacedOnANE", "mps.noGPUActivity"]
        if gpu:
            attrs["symbol1"].pop()
        module = {"Key to Symbol Name": symbols, "Entry Function Attributes": attrs}
        package = {"Optimized Modules": {json.dumps(list(symbols)): module}}
        if extra is not None:
            package["Other"] = json.dumps({"aneBondedCompileMode": extra})
        self.path.write_bytes(plistlib.dumps({"Package Version": {"7.1.2": package}}))

    def test_valid(self):
        for arch, mode in (("h17g", 1), ("h18p", 1), ("h18g", 2), ("h19p", 2)):
            self.write(arch=arch, mode=mode)
            self.assertEqual(verify_manifest(self.path, arch, 2), (2, 4))

    def test_wrong_placement(self):
        for options in ({"mode": 0}, {"mode": 1}, {"arch": "h18g"}, {"extra": 0},
                        {"omit": True}, {"duplicate": True}, {"gpu": True}):
            with self.subTest(options=options):
                self.write(**options)
                with self.assertRaises(ValueError):
                    verify_manifest(self.path, "h19p", 2)
        self.write()
        with self.assertRaises(ValueError):
            verify_manifest(self.path, "h19p", 1)
