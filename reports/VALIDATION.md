# Local validation

- Python used for lightweight checks: 3.13.4.
- `python3 -m unittest discover -s tests -v`: **5 checks passed**.
- Python scripts and all cleaned notebook code cells parse successfully.
- Cleaned notebook has unique cell IDs, empty outputs and null execution counts.
- Original notebook SHA-256 matches the historical evidence report.
- Archive checks cover normal extraction, existing destinations, traversal, absolute paths and symlinks.
- Dataset inventory checks cover valid split/class folders, missing images and exact cross-split duplicates.
- Caption checks cover invalid tasks, missing paths and mocked processor/model inference behavior.
- All three command-line help entry points run without requiring ML imports.
- Common private-key/API-token patterns were not found in the original notebook. This is a limited pattern check, not a comprehensive secret audit.

Not performed: dependency installation/resolution, formal nbformat-schema validation, dataset download, full training, pretrained weight loading, real caption generation, rendered notebook inspection, or a fresh top-to-bottom notebook run. The proposed Python 3.12 ML environment remains unverified. No new ML results are claimed.
