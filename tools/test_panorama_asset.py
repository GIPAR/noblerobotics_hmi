"""JPEG metadata regression tests; no services or original Downloads required."""
import hashlib
import json
from pathlib import Path
import unittest

from panorama_asset import (PRIVATE_METADATA_MARKERS, jpeg_dimensions,
                            jpeg_segments, panorama_provenance,
                            strip_private_metadata)


def marker(code, payload=b''):
    return bytes([0xFF, code]) + (len(payload) + 2).to_bytes(2, 'big') + payload


class PanoramaAssetTests(unittest.TestCase):
    def test_metadata_removed_without_changing_scans_color_or_icc(self):
        # Synthetic marker fixture exercises stuffed bytes, restart markers,
        # fill bytes and metadata between progressive scans.
        frame = b'\x08\x00\x02\x00\x03\x01\x01\x11\x00'
        headers = (b'\xff\xd8' + marker(0xE0, b'JFIF\0') +
                   marker(0xE2, b'ICC_PROFILE\0\x01\x01profile') +
                   marker(0xDB, b'quantization') + marker(0xC2, frame) +
                   marker(0xC4, b'huffman') + marker(0xDD, b'\0\x04'))
        first_scan = marker(0xDA, b'first') + b'\x01\xff\x00\x02\xff\xd0\x03'
        second_scan = marker(0xDA, b'second') + b'\x04\xff\xff\xd1\x05'
        clean = headers + first_scan + second_scan + b'\xff\xd9'
        original = (headers + marker(0xE1, b'Exif\0\0GPS-fixture') +
                    marker(0xE1, b'http://ns.adobe.com/xap/1.0/\0XMP-fixture') +
                    marker(0xED, b'Photoshop 3.0\0IPTC-fixture') +
                    marker(0xFE, b'location-fixture') + first_scan +
                    marker(0xE1, b'Exif\0\0between-scans') + second_scan + b'\xff\xd9')
        result = strip_private_metadata(original)
        self.assertEqual(result, clean)
        self.assertEqual(strip_private_metadata(result), result)
        self.assertEqual(jpeg_dimensions(result), (3, 2))
        self.assertFalse(PRIVATE_METADATA_MARKERS.intersection(p.marker for p in jpeg_segments(result)))
        provenance = panorama_provenance(Path('fixture.jpeg'), original, result)
        self.assertEqual(provenance['origin'], 'fixture.jpeg')
        self.assertEqual(provenance['source_sha256'], hashlib.sha256(original).hexdigest())
        self.assertEqual(provenance['asset_sha256'], hashlib.sha256(clean).hexdigest())
        self.assertTrue(provenance['metadata_cleaned'])

    def test_malformed_input_is_rejected(self):
        for data in [b'', b'not a JPEG', b'\xff\xd8', b'\xff\xd8\xff',
                     b'\xff\xd8\xff\xe1\0\x01', b'\xff\xd8\xff\xe1\0\x05x',
                     b'\xff\xd8' + marker(0xDA) + b'no-end',
                     b'\xff\xd8\xff\xd9trailing-data']:
            with self.subTest(data=data), self.assertRaises(ValueError):
                strip_private_metadata(data)

    def test_distributed_asset_matches_provenance_and_has_no_private_metadata(self):
        folder = Path(__file__).resolve().parents[1] / 'frontend/public/assets/selection'
        asset = (folder / 'lab_panorama.jpg').read_bytes()
        provenance = json.loads((folder / 'lab_panorama.jpg.json').read_text())
        self.assertEqual(strip_private_metadata(asset), asset)
        self.assertEqual(hashlib.sha256(asset).hexdigest(), provenance['asset_sha256'])
        self.assertEqual(len(asset), provenance['asset_bytes'])
        self.assertEqual(jpeg_dimensions(asset), (provenance['width'], provenance['height']))
        self.assertEqual(jpeg_dimensions(asset), (16366, 3736))
        self.assertEqual(Path(provenance['origin']).name, provenance['origin'])
        self.assertTrue(provenance['metadata_cleaned'])
        self.assertFalse(provenance['generated'])
        self.assertNotEqual(provenance['source_sha256'], provenance['asset_sha256'])


if __name__ == '__main__':
    unittest.main()
